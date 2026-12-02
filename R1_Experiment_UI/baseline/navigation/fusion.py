"""Driver-free SE(2) estimator and stop gate for an isolated parking study."""

from dataclasses import dataclass

from enum import Enum

from math import hypot, isfinite, pi, sin

from pathlib import Path

import sys

import numpy as np

from .terminal import Interval, intersect_partial

from .parking_odometry import Pose, WheelError, chord, rotate, wrap

STEP_MS, TICK_MS, FRESH_MS = 10, 20, 100

ZERO = (0., 0., 0.)

class Kind(str, Enum):
    FULL = 'CONFIRMED_FULL'
    PARTIAL = 'CONFIRMED_PARTIAL'
    RAW = 'UNASSIGNED_LINE'
    ODOM = 'BOUNDED_ODOM'
    UNKNOWN = 'UNKNOWN'

@dataclass(frozen=True)
class Wheel:
    ms: int
    angles: tuple
    speed: tuple

@dataclass(frozen=True)
class TargetEvidence:
    """Output of a separate instance verifier. Archive replay supplies no certificate."""
    target: str
    instance: str
    proof_ids: tuple[str, ...]
    valid_from_ms: int
    valid_through_ms: int
    valid_from_ns: int
    valid_through_ns: int
    scope: str

    def covers(self, frame):
        return (self.target == frame.target and bool(self.instance) and frame.instance == self.instance
                and self.scope == 'synthetic_interval_test_only'
                and len(set(self.proof_ids)) >= 2 and all(self.proof_ids)
                and self.valid_from_ms <= frame.capture_ms <= frame.consume_ms <= self.valid_through_ms
                and self.valid_from_ns <= frame.capture_ns <= frame.consume_ns <= self.valid_through_ns)

@dataclass(frozen=True)
class Frame:
    key: str
    sequence: int
    capture_ms: int
    consume_ms: int
    capture_ns: int
    consume_ns: int
    kind: Kind
    target: str | None = None
    instance: str | None = None
    box_in_body: Pose | None = None
    line: object = None
    ambiguous: bool = False

@dataclass(frozen=True)
class Assumptions:
    # Real replay supplies none. These values belong to explicitly synthetic fixtures.
    full_errors: tuple
    line_errors: tuple
    wheel: WheelError
    prediction_ms: int

    def __post_init__(self):
        if (len(self.full_errors) != 3 or len(self.line_errors) != 2 or not isinstance(self.wheel, WheelError)
                or not all(isfinite(v) and v >= 0 for v in (*self.full_errors, *self.line_errors))
                or type(self.prediction_ms) is not int or self.prediction_ms < 0):
            raise ValueError('finite model assumptions required')

@dataclass(frozen=True)
class Estimate:
    kind: Kind
    pose: Pose | None = None  # B in box axes. The desired pose is the geometrical center and alignment.
    interval: tuple | None = None
    reason: str | None = None
    measurement: bool = False
    at_ms: int | None = None

def in_box(box_in_body):
    yaw = -box_in_body.yaw
    return Pose(*rotate(-box_in_body.x, -box_in_body.y, yaw), yaw)

def pose_values(pose):
    return pose.x, pose.y, pose.yaw

def intervals(pose, errors):
    return tuple(Interval(v-e, v+e) for v, e in zip(pose_values(pose), errors, strict=True))

def midpoint(bounds):
    return Pose(*((i.low+i.high)/2 for i in bounds))

def compose(pose, step):
    x, y, a = step
    sinc = sin(a)/a if a else 1.
    cosc = 2*sin(a/2)**2/a if a else 0.
    dx, dy = rotate(sinc*x-cosc*y, cosc*x+sinc*y, pose.yaw)
    return Pose(pose.x+dx, pose.y+dy, pose.yaw+a)

class WheelModel:
    def __init__(self, kinematics, speed_limit):
        self.forward = kinematics.forward_matrix
        self.inverse = kinematics.inverse_matrix
        self.abs_forward = np.abs(self.forward)
        self.limit = speed_limit

    def valid(self, wheel):
        return (type(wheel.ms) is int and wheel.ms >= 0 and len(wheel.angles) == len(wheel.speed) == 4
                and all(map(isfinite, (*wheel.angles, *wheel.speed))) and max(map(abs, wheel.speed)) <= self.limit)

    def delta(self, a, b):
        if b.ms-a.ms != STEP_MS or not (self.valid(a) and self.valid(b)):
            raise ValueError('WHEEL_CADENCE_OR_VALUE_INVALID')
        delta = np.subtract(b.angles, a.angles)
        rate = delta/(STEP_MS/1000)
        # F-archived canonical feedback is a post-substep sample. V4 precision allowance.
        if np.max(np.abs(rate-b.speed)) > 1e-6 or np.max(np.abs(rate-self.inverse@(self.forward@rate))) > 1e-6:
            raise ValueError('WHEEL_ANGLE_RATE_OR_CONSISTENCY')
        return delta

    def propagate(self, pose, bound, delta, dt, error):
        step = self.forward@delta
        predicted = compose(pose, step)
        if bound is None or error is None:
            return predicted, None
        ex, ey, ea = self.abs_forward@(np.asarray(error.relative_scale)*np.abs(delta)+error.increment_rad)
        yaw_rate_error = ea+dt*error.drift_rad_s
        h = [(i.high-i.low)/2 for i in bound]
        # Bound a constant-twist substep over its whole interval. Any time within it
        # incurs at most the full translational perturbation and this angular chord.
        translation = hypot(ex, ey)+dt*error.slip_m_s+chord(hypot(*step[:2]), h[2]+yaw_rate_error)
        return predicted, intervals(predicted, (h[0]+translation, h[1]+translation, h[2]+yaw_rate_error))

    def advance(self, pose, bound, samples, model):
        for a,b in zip(samples, samples[1:]):
            pose, bound = self.propagate(pose, bound, self.delta(a,b), STEP_MS/1000, model)
        return pose, bound

class Estimator:
    """Keep the saved filter at capture time, then project a copy to consumption time."""

    def __init__(self, wheels, length, tape, bounds=None, certificate=None):
        self.wheels, self.length, self.tape = wheels, length, tape
        self.bounds, self.certificate = bounds, certificate
        self.frame = self.pose = self.interval = self.last_measure = None
        self.seen, self.samples = set(), {}
        self.fault = None

    def diagnose_window(self, frame, samples):
        prior = self.frame
        if (not isinstance(frame.kind, Kind) or not frame.key or frame.key in self.seen
                or type(frame.sequence) is not int or frame.sequence < 0
                or any(type(v) is not int or v < 0 for v in
                       (frame.capture_ms, frame.consume_ms, frame.capture_ns, frame.consume_ns))
                or (prior and (frame.sequence != prior.sequence+1 or frame.capture_ms <= prior.capture_ms
                               or frame.capture_ns <= prior.capture_ns or frame.consume_ns <= prior.consume_ns
                               or frame.consume_ms < prior.consume_ms))):
            raise ValueError('FRAME_ORDER_OR_DUPLICATE')
        if not (0 <= frame.consume_ms-frame.capture_ms <= FRESH_MS
                and 0 <= frame.consume_ns-frame.capture_ns <= FRESH_MS*1_000_000):
            raise ValueError('FRAME_STALE_OR_FUTURE')
        first = prior.capture_ms if prior else frame.capture_ms
        if (not samples or samples[0].ms != first or samples[-1].ms != frame.consume_ms
                or not self.wheels.valid(samples[0]) or frame.capture_ms not in {s.ms for s in samples}):
            raise ValueError('WHEEL_CAPTURE_CONSUMPTION_ALIGNMENT')
        for a,b in zip(samples, samples[1:]):
            self.wheels.delta(a,b)
        if any(s.ms in self.samples and self.samples[s.ms] != s for s in samples):
            raise ValueError('WHEEL_OVERLAP_REWRITTEN')
        return (frame.capture_ms-first)//STEP_MS

    def update(self, frame, samples):
        if self.fault:
            return Estimate(Kind.UNKNOWN, reason=self.fault)
        try:
            ix = self.diagnose_window(frame, samples)
        except ValueError as exc:
            self.fault = str(exc)
            return Estimate(Kind.UNKNOWN, reason=self.fault)
        self.frame = frame
        self.seen.add(frame.key)
        self.samples = {s.ms:s for s in samples[ix:]}
        if frame.ambiguous:
            self.fault = 'AMBIGUOUS_INSTANCE'
            return Estimate(Kind.UNKNOWN, reason=self.fault)
        if frame.kind == Kind.RAW:
            # Neither a label nor geometrical agreement can promote this type.
            self.fault = 'UNASSIGNED_LINE_NO_UPDATE'
            return Estimate(Kind.RAW, reason=self.fault)
        if self.certificate is None or not self.certificate.covers(frame):
            self.fault = 'INSTANCE_NOT_CERTIFIED'
            return Estimate(Kind.UNKNOWN, reason=self.fault)
        if self.bounds is None:
            self.fault = 'MEASUREMENT_OR_WHEEL_BOUND_UNKNOWN'
            return Estimate(Kind.UNKNOWN, reason=self.fault)
        pose, bound = self.pose, self.interval
        if pose is not None:
            pose, bound = self.wheels.advance(pose, bound, samples[:ix+1], self.bounds.wheel)
        measured = False
        if frame.kind == Kind.FULL:
            fix = frame.box_in_body
            if fix is None or not all(isfinite(v) for v in pose_values(fix)) or abs(fix.yaw) >= pi/2:
                self.fault = 'FULL_POSE_INVALID'
                return Estimate(Kind.UNKNOWN, reason=self.fault)
            candidate = intervals(in_box(fix), self.bounds.full_errors)
            bound = candidate if bound is None else tuple(a.intersect(b) for a,b in zip(bound,candidate,strict=True))
            if any(i is None for i in bound):
                self.fault = 'FULL_INTERVAL_CONFLICT'
                return Estimate(Kind.UNKNOWN, reason=self.fault)
            pose, measured = midpoint(bound), True
        elif frame.kind == Kind.PARTIAL:
            if (bound is None or frame.line is None or not isfinite(frame.line.rho_m) or frame.line.rho_m<=0
                    or not isfinite(frame.line.normal_rad) or abs(wrap(frame.line.normal_rad))>=pi/2
                    or bound[2].low <= -pi/2 or bound[2].high >= pi/2):
                self.fault = 'NO_FULL_ANCHOR_OR_LINE_BRANCH_AMBIGUOUS'
                return Estimate(Kind.UNKNOWN, reason=self.fault)
            fused = intersect_partial(bound, frame.line, self.length, self.tape, *self.bounds.line_errors)
            if fused is None:
                self.fault = 'PARTIAL_INTERVAL_CONFLICT'
                return Estimate(Kind.UNKNOWN, reason=self.fault)
            assert fused[1] == bound[1]
            bound, pose, measured = fused, midpoint(fused), True
        if measured:
            self.last_measure = (frame.capture_ms, frame.capture_ns)
        elif (pose is None or self.last_measure is None or
              max(frame.consume_ms-self.last_measure[0], (frame.consume_ns-self.last_measure[1])/1e6) > self.bounds.prediction_ms):
            self.fault = 'PREDICTION_HORIZON_OR_ANCHOR_MISSING'
            return Estimate(Kind.UNKNOWN, reason=self.fault)
        self.pose, self.interval = pose, bound
        pose, bound = self.wheels.advance(pose, bound, samples[ix:], self.bounds.wheel)
        return Estimate(frame.kind if measured else Kind.ODOM, pose, bound, measurement=measured, at_ms=frame.consume_ms)


