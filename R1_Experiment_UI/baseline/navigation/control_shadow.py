"""Advisory only. This module has no drive or actuation entry point."""

from dataclasses import dataclass

from math import copysign, cos, hypot, isfinite, radians, sin

from .fusion import Kind, STEP_MS, TICK_MS, ZERO, chord, rotate, wrap

ALIGN_M, ALIGN_RAD, FORWARD_M_S, LATERAL_M_S, YAW_RAD_S = .00025, .002, .025, .015, .40

def advisory(estimate, *, full_visible, applied_forward=0., until_latch_ms=0):
    if estimate.pose is None:
        return ZERO, 'NO_RELATIVE_POSE'
    p = estimate.pose
    if abs(p.yaw) > ALIGN_RAD:
        if not full_visible:
            return ZERO, 'ALIGNMENT_NEEDED_AFTER_FULL_LOSS'
        return (0., 0., -copysign(min(abs(p.yaw)/(TICK_MS/1000), YAW_RAD_S),p.yaw)), 'ALIGN_YAW_WHILE_FULL'
    if abs(p.y) > ALIGN_M:
        if not full_visible:
            return ZERO, 'TANGENT_CORRECTION_REQUIRES_FULL'
        # Move along the box tangent, expressed in body coordinates.
        vx, vy = rotate(0., -copysign(min(abs(p.y)/(TICK_MS/1000),LATERAL_M_S),p.y), -p.yaw)
        return (vx, vy, 0.), 'ALIGN_TANGENT_WHILE_FULL'
    # State is already at consumption; reserve only future old-command travel and
    # one commanded period plus the possible B02 extra period at the new speed.
    remaining = -p.x - max(0., applied_forward) * until_latch_ms/1000
    if remaining <= ALIGN_M:
        return ZERO, 'REQUEST_ZERO_AND_HOLD'
    v = min(FORWARD_M_S, remaining/(2*TICK_MS/1000))
    vx, vy = rotate(v, 0., -p.yaw) if full_visible else (v,0.)
    return (vx,vy,0.), 'ADVANCE_TOWARD_BOX_CENTER'

@dataclass(frozen=True)
class LatchWindow:
    applied_at_ms: int
    deadline_ns: int
    issued_ns: int

    def delay(self, now_ms, consume_ns):
        delay = self.applied_at_ms-now_ms
        if not (0<=delay<=TICK_MS and self.applied_at_ms%TICK_MS==0
                and delay%STEP_MS==0 and 0<=consume_ns<=self.issued_ns<=self.deadline_ns):
            return None
        return delay

@dataclass(frozen=True)
class StopModel:
    # B02 only identifies the ideal forward hold phase. Turns and sideways stops
    # use this model only in declared synthetic experiments, not based on B02.
    settle_extra_ms: int
    footprint_error_m: float
    corridor_verified: bool
    scope: str

    def valid(self):
        return (self.scope == 'synthetic_interval_test_only' and self.settle_extra_ms == TICK_MS
                and isfinite(self.footprint_error_m) and self.footprint_error_m>=0 and self.corridor_verified is True)

def edge_margin(pose, foot):
    h, w = foot.half_length, foot.half_width
    c, s = abs(cos(pose.yaw)), abs(sin(pose.yaw))
    ex, ey = h*c+w*s, h*s+w*c
    return (foot.box_half_width-pose.y-ey, foot.box_half_width+pose.y-ey,
            foot.box_half_length+pose.x-ex, foot.box_half_length-pose.x-ex)

def lower_edges(pose, bound, foot, footprint_error):
    tx, ty, yaw = [(b.high-b.low)/2 for b in bound]
    swing = chord(foot.radius, yaw)+footprint_error
    return tuple(m-r-swing for m,r in zip(edge_margin(pose,foot),(ty,ty,tx,tx),strict=True))

def swept_edges(estimate, old, requested, delay, stop, wheels, wheel_error, foot):
    p, b = estimate.pose, estimate.interval
    corridor = endpoint = lower_edges(p,b,foot,stop.footprint_error_m)
    spans = ((old,delay),(requested,TICK_MS),(requested,stop.settle_extra_ms))
    for command, ms in spans:
        for _ in range(ms//STEP_MS):
            dt = STEP_MS/1000
            delta = wheels.inverse@command*dt
            before = p
            p, b = wheels.propagate(p,b,delta,dt,wheel_error)
            following = lower_edges(p,b,foot,stop.footprint_error_m)
            # Constant-twist nominal corner sagitta; use end-step error radii at
            # both endpoints to also cover growing uncertainty inside the substep.
            start_in_end_envelope = lower_edges(before,b,foot,stop.footprint_error_m)
            sag = (hypot(*command[:2])*abs(command[2])+foot.radius*command[2]**2)*dt**2/8
            corridor = tuple(min(k,min(a,z)-sag) for k,a,z in zip(corridor,start_in_end_envelope,following,strict=True))
            endpoint = following
    return {'edge_order':['left','right','near','far'], 'sweep_lower_m':corridor, 'stop_end_lower_m':endpoint,
            'already_propagated_to_consume_ms':estimate.at_ms, 'future_segments_ms':[ms for _,ms in spans],
            'extra_hold_displacement_m':hypot(*requested[:2])*stop.settle_extra_ms/1000}

class Gate:
    def __init__(self):
        self.latched = None

    def assess(self, est, frame, command, wheel_speed, wheels, model, foot, stop=None, latch=None):
        delay = latch.delay(frame.consume_ms,frame.consume_ns) if latch else None
        proof = None
        reason = est.reason
        if reason is None and (est.pose is None or est.kind not in (Kind.FULL,Kind.PARTIAL,Kind.ODOM)
                               or est.interval is None or model is None or est.at_ms != frame.consume_ms):
            reason = 'QUALIFIED_POSE_OR_BOUND_UNKNOWN'
        if reason is None and (stop is None or not stop.valid()):
            reason = 'STOP_OR_CORRIDOR_BOUND_UNKNOWN'
        if reason is None and delay is None:
            reason = 'LATCH_WINDOW_MISSED_OR_UNVERIFIED'
        if reason is None:
            old = tuple(map(float,wheels.forward@wheel_speed))
            proof = swept_edges(est,old,command,delay,stop,wheels,model.wheel,foot)
            # Entrance (near) is intentionally open during approach. A stop can
            # be safe outside the box, but it has no completed-parking credit.
            if any(proof['sweep_lower_m'][i]<=0 for i in (0,1,3)):
                reason = 'SWEEP_OR_STOP_MARGIN_NOT_POSITIVE'
        self.latched = self.latched or reason
        return {'verdict':'STOP_LATCHED' if self.latched else 'ELIGIBLE_IN_SYNTHETIC_MODEL_ONLY',
                'reason':self.latched, 'current_reason':reason, 'geometry':proof,
                'terminal_four_edges_positive':bool(proof and min(proof['stop_end_lower_m'])>0),
                'authorized_drive_command':ZERO}

class Hold:
    """Count real ordered feedback samples separately from the hypothetical plan."""

    def __init__(self):
        self.anchor = self.last = None

    def observe(self, tick, pose, speeds, zero_requested):
        if (not zero_requested or pose is None or len(speeds)!=4 or not all(map(isfinite,speeds))
                or max(map(abs,speeds))>.05 or (self.last is not None and tick-self.last!=STEP_MS)):
            self.anchor, self.last = None, tick
            return 0
        if (self.anchor is None or hypot(pose.x-self.anchor[1].x,pose.y-self.anchor[1].y)>.001
                or abs(wrap(pose.yaw-self.anchor[1].yaw))>radians(.5)):
            self.anchor = tick,pose
        self.last = tick
        return tick-self.anchor[0]


