"""Development policy. Inputs are RGB, canonical encoder receipts and nominal layout."""

from dataclasses import asdict, dataclass

from hashlib import sha256

import json

from math import atan, atan2, cos, pi, sin

from pathlib import Path

from time import perf_counter_ns

import numpy as np

from PIL import Image

from .vision_adapter import CaptureStamp, Frame, FrozenVision, VisionDirections

from .state_machine import Navigation, Phase, Settings, Signal, Tick

from .fusion import Pose, Wheel, WheelModel

from .ground import Corridor, GroundVision

from .sensors import runs

from .contracts import BodyVelocityCommand

ZERO = BodyVelocityCommand(v_x=0., v_y=0., yaw_rate=0.)

PERIOD_S = .020

SIDE = {"LEFT": 1, "RIGHT": -1}

def angle(a, b):
    return atan2(sin(a-b), cos(a-b))

def clip(value, maximum):
    return max(-maximum, min(maximum, value))

def transverse_bands(rgb, ground):
    """Find a fully bracketed cross-road stroke from its variable pixel width."""
    central = slice(60, 260)
    amber = ground.masks(rgb)[:, central].mean(axis=1)
    dark = (rgb.max(axis=2) < 45)[:, central].mean(axis=1)
    camera = ground.camera
    found = []
    for lo, hi in runs(dark >= .75):
        if lo < 2 or hi+1 >= len(amber) or min(amber[lo-2], amber[hi+1]) < .75:
            continue
        try:
            edges = camera.ground([(camera.principal[0], lo), (camera.principal[0], hi)], 0.)
        except ValueError:
            continue
        width = float(edges[0, 0]-edges[1, 0])
        if .012 <= width <= .028:
            found.append({"row_edge_px": [int(lo), int(hi)], "body_width_m": width,
                          "body_center_m": float(edges[:, 0].mean()), "min_dark_support": float(dark[lo:hi].min())})
    return found

def interrupted_tape_pair(rgb, ground):
    """Fit actual supported rows across a small occlusion, without inventing rows."""
    amber = ground.masks(rgb)
    dark = rgb.max(axis=2) < 60
    segments = []
    for row in ground.lane_rows:
        centers = [(lo+hi)/2 for lo, hi in runs(dark[row])
                   if 3 <= lo < hi <= rgb.shape[1]-3 and hi-lo <= 30
                   and amber[row, lo-3:lo].any() and amber[row, hi:hi+3].any()]
        if len(centers) != 2 or not centers[0] < ground.camera.principal[0] < centers[1]:
            continue
        left, right = ground.camera.ground([(u, row+.5) for u in centers], 0.)
        if not .27 <= left[1]-right[1] <= .33:
            continue
        if not segments or row-segments[-1][-1][0] > 6:
            segments.append([])
        segments[-1].append((int(row), left[0], left[1], right[1]))
    fits = []
    for segment in segments:
        if len(segment) < 12:
            continue
        rows, x, left, right = np.asarray(segment).T
        span = float(np.ptp(x))
        if span < .075 or len(rows) / (rows[-1]-rows[0]+1) < .75:
            continue
        l, r = np.polyfit(x, left, 1), np.polyfit(x, right, 1)
        residual = np.r_[left-np.polyval(l, x), right-np.polyval(r, x)]
        rms = float(np.sqrt(np.mean(residual**2)))
        if rms <= .006 and np.max(np.abs(residual)) <= .012 and abs(l[0]-r[0]) <= .08:
            fits.append(Corridor("BLACK_TAPE_WITH_GAPPED_SUPPORT", float((l[1]+r[1])/2),
                                 atan((l[0]+r[0])/2), float(np.median(left-right)),
                                 len(rows), span, rms))
    return fits[0] if len(fits) == 1 else None

@dataclass(frozen=True)
class Layout:
    """Displacements from the nominal spawn. The measurements cannot recalibrate this prior."""

    station: float
    pivot: float
    branch_x: float
    branch_port: float
    far_tape_x: float
    parking_observation_limit: float

    @classmethod
    def from_reference(cls, reference, snapshot):
        start = reference.start.x
        far = reference.branch_x + snapshot.parameters.scene.road_clear_width_m / 2
        return cls(reference.observation.x-start, reference.pivot.x-start, reference.branch_x-start,
                   reference.branch_entry_y_abs, far-start,
                   abs(snapshot.parameters.scene.hm_center_m[1]) - .045)

class Navigator:
    def __init__(self, target, run_id, layout, frozen, settings, ground, parking, kinematics):
        self.run_id, self.target, self.layout = run_id, target, layout
        self.reader = VisionDirections(frozen, target, run_id, settings)
        self.settings, self.ground, self.parking = settings, ground, parking
        self.model = WheelModel(kinematics, 10.)
        self.nav = Navigation(target, settings, 0)
        self.pose = Pose(0., 0., 0.)
        self.wheel = None
        self.rest_ms = 0
        self.state = "APPROACH"
        self.open_ms = None
        self.capture_sequence = 0
        self.last_frame_ms = self.last_frame_ns = None
        self.lock = None
        self.first_fault = None
        self.confirmations = []
        self.turn = self.branch = self.parking_observation = None
        self.lane_count = 0
        self.last_branch_lane_ms = None
        self.parking_hits = []

    def stop(self, why):
        if self.first_fault is None:
            self.first_fault = why
        self.state = "SAFE_STOP"
        return ZERO

    def encoder(self, wheel):
        if not self.model.valid(wheel):
            raise ValueError("INVALID_NATIVE_WHEEL_RECEIPT")
        if self.wheel is None:
            if wheel.ms != 0 or any(wheel.angles) or any(wheel.speed):
                raise ValueError("INVALID_NATIVE_WHEEL_ORIGIN")
        else:
            delta = self.model.delta(self.wheel, wheel)
            self.pose, _ = self.model.propagate(self.pose, None, delta, .010, None)
            self.rest_ms = self.rest_ms+10 if not any(wheel.speed) and not any(delta) else 0
        self.wheel = wheel

    def local_command(self, speed, corridor, offset, heading, cap):
        if corridor:
            # Use a valid local lane fit. Limit correction near the known road end.
            offset, heading = corridor["lateral_m"], corridor["heading_rad"]
        return BodyVelocityCommand(v_x=speed, v_y=clip(offset, cap),
                                   yaw_rate=clip(2 * heading, .2))

    def frame(self, rgb, sim_ms, capture_ns, *, clock_ns=perf_counter_ns):
        if self.first_fault:
            return ZERO, {"first_fault": self.first_fault}
        if (self.wheel is None or self.wheel.ms != sim_ms
                or (self.last_frame_ms is not None and (sim_ms-self.last_frame_ms != 20
                                                        or capture_ns <= self.last_frame_ns))):
            return self.stop("RGB_OR_WHEEL_CAUSAL_ORDER"), {"first_fault": self.first_fault}
        self.last_frame_ms, self.last_frame_ns = sim_ms, capture_ns
        sequence = self.capture_sequence
        self.capture_sequence += 1
        stamp = CaptureStamp(self.run_id, f"{self.run_id}:{sequence}", sequence, sim_ms)
        road = self.ground.observe(rgb, transverse=self.state in ("APPROACH", "OBSERVE", "TO_PIVOT"))
        if self.state == "TO_PIVOT" and abs(self.layout.pivot-self.pose.x) <= .015:
            road["pivot_bands"] = transverse_bands(rgb, self.ground)
        if (self.state in ("ACQUIRE_BRANCH", "FOLLOW_BRANCH")
                and road["corridor"] is None and not road["corridor_conflict"]):
            pair = interrupted_tape_pair(rgb, self.ground)
            if pair:
                road["corridor"] = asdict(pair)
        recognition = parking = None
        if self.state in ("APPROACH", "OBSERVE") and self.pose.x >= self.layout.station - .035:
            if self.open_ms is None:
                self.open_ms = sim_ms
            recognition = self.reader.observe(Frame(stamp, rgb), sim_ms, self.open_ms)
        if self.state in ("ACQUIRE_BRANCH", "FOLLOW_BRANCH"):
            parking = self.parking.inspect(Image.fromarray(rgb), self.target)
        decision_ns = clock_ns()
        evidence = {"capture": asdict(stamp), "capture_ns": capture_ns, "consume_ns": decision_ns,
                    "consume_ms": sim_ms, "road": road, "relative_odometry": asdict(self.pose),
                    "recognition": asdict(recognition) if recognition else None,
                    "parking": asdict(parking) if parking else None}
        if not 0 <= decision_ns-capture_ns <= self.settings.max_age_ms * 1_000_000:
            return self.stop("DEVELOPMENT_RGB_WALL_AGE"), {**evidence, "first_fault": self.first_fault}
        if road["corridor_conflict"]:
            return self.stop("RGB_CORRIDOR_CONFLICT"), {**evidence, "first_fault": self.first_fault}
        if recognition:
            if (recognition.reason or "").startswith("PERCEPTION_ERROR"):
                return self.stop(recognition.reason), {**evidence, "first_fault": self.first_fault}
            signal = Signal.WINDOW_OPEN if self.nav.phase == Phase.APPROACH else Signal.NONE
            record = self.nav.step(Tick(sim_ms, signal,
                                        (recognition.event,) if recognition.event else ()))
            evidence["direction_decision"] = asdict(record)
            if record.phase == Phase.SAFE_STOP:
                return self.stop(record.reason), {**evidence, "first_fault": self.first_fault}
            if record.observation_decisions == ("counted",):
                if record.confirmation_count == 1:
                    self.confirmations.clear()
                self.confirmations.append({"capture": asdict(stamp), "capture_ns": capture_ns,
                                           "consume_ns": decision_ns, "consume_ms": sim_ms,
                                           "pixel_sha256": recognition.rgb_sha256,
                                           "paper_track": recognition.event.paper_track,
                                           "relative_odometry": asdict(self.pose)})
            elif not record.confirmation_count:
                self.confirmations.clear()
            if record.locked_direction:
                self.lock = {"direction": record.locked_direction, "at_ms": sim_ms,
                             "confirmations": tuple(self.confirmations)}
                self.state = "TO_PIVOT"
        command = self.decide(road, parking, stamp)
        evidence.update(state=self.state, first_fault=self.first_fault)
        return command, evidence

    def decide(self, road, parking, stamp):
        corridor, pose, layout = road["corridor"], self.pose, self.layout
        if self.state in ("APPROACH", "OBSERVE", "TO_PIVOT"):
            if abs(pose.y) > .024 or abs(pose.yaw) > .12:
                return self.stop("APPROACH_ODOMETRY_OUTSIDE_DEVELOPMENT_TUBE")
            goal = layout.pivot if self.lock else layout.station
            remaining = goal-pose.x
            if remaining > 1e-7:
                # A corridor is often clipped near the T. Continue only along the
                # nominal approach tube using encoders, with no compensating blind turn.
                return self.local_command(min(.050, remaining/PERIOD_S), corridor,
                                          -pose.y, -pose.yaw, .008)
            if self.lock is None:
                self.state = "OBSERVE"
                return ZERO
            if self.rest_ms < 20:
                return ZERO
            bands = road.get("pivot_bands", [])
            if len(bands) != 1:
                return self.stop("PIVOT_TRANSVERSE_UNOBSERVED")
            observed = bands[0]["body_center_m"]
            expected = layout.far_tape_x-pose.x
            if abs(observed-expected) > .035:
                return self.stop("PIVOT_TRANSVERSE_INCONSISTENT_WITH_LAYOUT")
            self.turn = {"at_ms": stamp.captured_ms, "capture_id": stamp.capture_id,
                         "relative_odometry": asdict(pose), "direction": self.lock["direction"],
                         "transverse_body_m": observed, "nominal_body_m": expected,
                         "source": "RGB_TRANSVERSE_AND_NOMINAL_LAYOUT_WITH_ENCODER_STOP"}
            self.state = "TURN"
        side = SIDE[self.lock["direction"]] if self.lock else 0
        desired_yaw = side * pi/2
        heading_error = angle(desired_yaw, pose.yaw)
        if self.state == "TURN":
            if abs(pose.x-layout.pivot) > .006 or abs(pose.y) > .024:
                return self.stop("PIVOT_DRIFT")
            if abs(heading_error) > .001:
                return BodyVelocityCommand(v_x=0., v_y=0., yaw_rate=clip(heading_error/PERIOD_S, .5))
            self.state = "RECENTER"
        if self.state == "RECENTER":
            remaining = layout.branch_x-pose.x
            if abs(remaining) > 1e-7:
                return BodyVelocityCommand(v_x=0., v_y=clip(-side*remaining/PERIOD_S, .025),
                                           yaw_rate=clip(2*heading_error, .2))
            self.state = "ACQUIRE_BRANCH"
        if self.state in ("ACQUIRE_BRANCH", "FOLLOW_BRANCH"):
            if (abs(heading_error) > .22 or abs(pose.x-layout.branch_x) > .03
                    or side*pose.y < -.025):
                return self.stop("BRANCH_SIGN_OR_LAYOUT_CONFLICT")
            valid = corridor and abs(corridor["heading_rad"]) < .13 and abs(corridor["lateral_m"]) < .035
            self.lane_count = self.lane_count+1 if valid else 0
            if valid:
                self.last_branch_lane_ms = stamp.captured_ms
            if self.lane_count >= 3 and side*pose.y >= layout.branch_port and self.branch is None:
                self.branch = {"at_ms": stamp.captured_ms, "capture_id": stamp.capture_id,
                               "direction": self.lock["direction"], "relative_odometry": asdict(pose),
                               "source": "RGB_CORRIDOR_SIGNED_ODOMETRY_NOMINAL_PORT",
                               "designated_exit_sensor_confirmed": "UNKNOWN"}
            if parking and parking.reason in ("WRONG_TARGET", "CONFLICTING_LABELS"):
                return self.stop(f"PARKING_{parking.reason}")
            parking_agrees = (parking is not None and parking.usable
                              and abs(parking.box.center_body[1]) < .035
                              and abs(parking.box.heading_body_rad) < .13)
            if parking_agrees and self.branch and valid:
                self.parking_hits.append(stamp.capture_id)
            else:
                self.parking_hits.clear()
            if len(self.parking_hits) == 2:
                self.parking_observation = {"at_ms": stamp.captured_ms, "target": self.target,
                                            "capture_ids": tuple(self.parking_hits),
                                            "rgb_box": asdict(parking.box),
                                            "labels": [asdict(label) for label in parking.labels]}
                self.state = "PARKING_OBSERVE"
                return ZERO
            if side*pose.y >= layout.parking_observation_limit:
                return self.stop("PARKING_TARGET_UNCONFIRMED_AT_DEVELOPMENT_LIMIT")
            if self.state == "ACQUIRE_BRANCH" and self.lane_count < 3:
                if not valid and stamp.captured_ms - self.turn["at_ms"] > 5_500:
                    return self.stop("BRANCH_CORRIDOR_UNACQUIRED")
                return ZERO
            if not valid:
                # A one-frame lane dropout need not discard a positively named
                # full parking box that still agrees with the nominal branch.
                # Do not count this fallback as a lane frame or use it to open
                # a branch. At most 100 ms from the last real lane measurement.
                if (corridor is None and self.last_branch_lane_ms is not None
                        and stamp.captured_ms-self.last_branch_lane_ms <= 100
                        and parking_agrees
                        and abs(heading_error) < .04):
                    road["branch_body_control_source"] = "NAMED_FULL_BOX_DURING_BRIEF_LANE_DROPOUT"
                    return self.local_command(.015, None, parking.box.center_body[1],
                                              parking.box.heading_body_rad, .004)
                return self.stop("BRANCH_CORRIDOR_LOST")
            self.state = "FOLLOW_BRANCH"
            road["branch_body_control_source"] = corridor["source"]
            return self.local_command(.035, corridor, 0., 0., .008)
        return ZERO

from .resources import inputs
