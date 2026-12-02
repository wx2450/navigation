"""Relative-pose parking control prototype. Commands are returned to offline callers only."""

from dataclasses import dataclass

from math import cos, hypot, isfinite, sin

from .parking_odometry import ErrorBound, Pose, WheelSample, chord, rotate, wrap

from .contracts import BodyVelocityCommand

ZERO = BodyVelocityCommand(v_x=0.,v_y=0.,yaw_rate=0.)

@dataclass(frozen=True)
class Footprint:
    half_length: float
    half_width: float
    box_half_length: float
    box_half_width: float

    def __post_init__(self):
        if not all(isfinite(v) and v>0 for v in (self.half_length,self.half_width,self.box_half_length,self.box_half_width)):
            raise ValueError('positive finite footprint dimensions required')

    @property
    def radius(self):
        return hypot(self.half_length,self.half_width)

@dataclass(frozen=True)
class BrakeBound:
    reaction_s: float
    deceleration_m_s2: float
    speed_error_m_s: float

    def __post_init__(self):
        if (not isfinite(self.reaction_s) or self.reaction_s<0 or not isfinite(self.deceleration_m_s2)
                or self.deceleration_m_s2<=0 or not isfinite(self.speed_error_m_s) or self.speed_error_m_s<0):
            raise ValueError('finite reaction and positive deceleration bounds required')

    def distance(self,speed,age):
        speed += self.speed_error_m_s
        return speed*(self.reaction_s+age)+speed**2/(2*self.deceleration_m_s2)

@dataclass(frozen=True)
class VisualFix:
    key: str
    sequence: int
    captured_ns: int
    target: str
    track: str
    name_and_box_matched: bool
    box: Pose | None
    bound: ErrorBound | None
    origin: str
    observed_name: str | None

@dataclass(frozen=True)
class Settings:
    max_visual_age_ns: int
    max_terminal_m: float
    align_position_m: float
    align_yaw_rad: float
    cruise_m_s: float
    turn_rad_s: float
    v1_position_m: float
    v1_yaw_rad: float
    v1_margin_m: float
    observe_deadline_ns: int
    max_terminal_ns: int

    def __post_init__(self):
        if (type(self.max_visual_age_ns) is not int or type(self.observe_deadline_ns) is not int
                or type(self.max_terminal_ns) is not int or self.max_terminal_ns<=0
                or self.observe_deadline_ns<=self.max_visual_age_ns or self.max_visual_age_ns<=0
                or not all(isfinite(v) and v>0 for v in (self.max_terminal_m,self.align_position_m,self.align_yaw_rad,
                   self.cruise_m_s,self.turn_rad_s,self.v1_position_m,self.v1_yaw_rad,self.v1_margin_m))):
            raise ValueError('invalid visual control settings')

@dataclass(frozen=True)
class Action:
    phase: str
    command: BodyVelocityCommand
    reason: str
    evidence: tuple[str,...]
    remaining_sweep_margin_lower_m: float | None = None
    terminal_full_body_margin_lower_m: float | None = None
    stopping_distance_upper_m: float | None = None

def margins(p: Pose, footprint: Footprint):
    """Clearance against side/far walls (entrance open) and against all four walls."""
    x,y = rotate(-p.x,-p.y,-p.yaw)
    c,s = abs(cos(p.yaw)),abs(sin(p.yaw))
    ex = footprint.half_length*c+footprint.half_width*s
    ey = footprint.half_length*s+footprint.half_width*c
    transit = min(footprint.box_half_width-abs(y)-ey,footprint.box_half_length-x-ex)
    return transit,min(transit,footprint.box_half_length+x-ex)

def footprint_uncertainty(pose,bound,footprint):
    # Box-frame yaw uncertainty also rotates the car center about the box center.
    return bound.position_m+chord(footprint.radius+hypot(pose.x,pose.y),bound.yaw_rad)

def terminal_clearance(current,forecast,footprint,stop_upper):
    """Straight nominal path: all three non-entrance wall margins are affine or concave."""
    if forecast is None or current.bound is None or forecast.bound is None or stop_upper is None:
        return None,None
    start,_ = margins(current.box_in_body,footprint)
    end,whole = margins(forecast.box_in_body,footprint)
    reach = footprint.radius+max(hypot(current.box_in_body.x,current.box_in_body.y),
                                 hypot(forecast.box_in_body.x,forecast.box_in_body.y))
    sweep_error = max(current.bound.position_m,forecast.bound.position_m)+chord(reach,max(current.bound.yaw_rad,forecast.bound.yaw_rad))
    terminal_error = footprint_uncertainty(forecast.box_in_body,forecast.bound,footprint)
    return min(start,end)-sweep_error-stop_upper,whole-terminal_error-stop_upper

def assessments(estimate,footprint,settings,*,hold_ms,safety_stopped):
    geometric = 'UNKNOWN'
    high_precision = 'UNKNOWN'
    if estimate is not None and estimate.box_in_body is not None and estimate.bound is not None:
        p,b = estimate.box_in_body,estimate.bound
        _,whole = margins(p,footprint)
        low = whole-footprint_uncertainty(p,b,footprint)
        geometric = 'PROVEN_INSIDE' if low>=0 else 'NOT_CERTIFIED'
        high_precision = ('V1_NUMERIC_BOUNDS_MET' if low>=settings.v1_margin_m and hypot(p.x,p.y)+b.position_m<=settings.v1_position_m
                          and abs(p.yaw)+b.yaw_rad<=settings.v1_yaw_rad and hold_ms>=500 else 'NOT_CERTIFIED')
    return {'geometric_full_body':geometric,'safe_stop':'OBSERVED' if safety_stopped and hold_ms>=500 else 'UNCONFIRMED',
            'archived_v1_precision_numeric_comparison_only':high_precision}

class VisualParking:
    def __init__(self,target,footprint,settings,odometer_factory,brake: BrakeBound | None,*,origin):
        self.target,self.footprint,self.cfg,self.factory,self.brake = target,footprint,settings,odometer_factory,brake
        self.origin = origin
        self.phase = 'PARK_OBSERVE'
        self.previous = self.anchor = self.odom = self.last_wheel = self.last_ns = self.opened_ns = None
        self.keys = set()
        self.proof = ()
        self.stop = None

    def _zero(self,reason):
        self.phase = 'PARK_STOP'
        self.stop = self.stop or reason
        return Action(self.phase,ZERO,self.stop,self.proof)

    def _time_ok(self,sample,now):
        model = self.odom if self.odom is not None else self.factory()
        if (type(now) is not int or now<0 or not model._valid(sample)
                or now<sample.ns or now-sample.ns>self.cfg.max_visual_age_ns
                or self.last_ns is not None and now<self.last_ns):
            return False
        return self.last_wheel is None or 0<sample.ns-self.last_wheel.ns<=model.max_gap_ns

    def _vision_valid(self,fix,now):
        if (fix.origin!=self.origin or fix.target!=self.target or not fix.track or fix.key in self.keys
                or fix.observed_name not in (None,self.target) or (fix.name_and_box_matched and fix.observed_name!=self.target)
                or type(fix.captured_ns) is not int or not 0<=now-fix.captured_ns<=self.cfg.max_visual_age_ns
                or type(fix.sequence) is not int or fix.sequence<0 or not fix.key):
            return False
        if fix.box is not None and not all(map(isfinite,(fix.box.x,fix.box.y,fix.box.yaw))):
            return False
        if self.previous and (fix.sequence<=self.previous.sequence or fix.captured_ns<=self.previous.captured_ns):
            return False
        self.keys.add(fix.key)
        return True

    def _visual_command(self,fix,now,sample):
        if fix.captured_ns!=sample.ns or fix.bound is None or self.brake is None:
            return self._zero('VISUAL_OR_BRAKING_BOUND_UNKNOWN')
        cfg,pose = self.cfg,fix.box
        if abs(pose.yaw)>cfg.align_yaw_rad:
            cmd = BodyVelocityCommand(v_x=0.,v_y=0.,yaw_rate=max(-cfg.turn_rad_s,min(pose.yaw,cfg.turn_rad_s)))
        elif abs(pose.y)>cfg.align_position_m:
            cmd = BodyVelocityCommand(v_x=0.,v_y=max(-cfg.cruise_m_s,min(pose.y,cfg.cruise_m_s)),yaw_rate=0.)
        else:
            self.phase = 'PARK_TRACK'
            cmd = BodyVelocityCommand(v_x=min(max(0.,pose.x),cfg.cruise_m_s),v_y=0.,yaw_rate=0.)
        wheel_model = self.factory()
        actual = wheel_model.forward@sample.speeds
        speed = max(hypot(cmd.v_x,cmd.v_y)+self.footprint.radius*abs(cmd.yaw_rate),
                    hypot(*actual[:2])+self.footprint.radius*abs(actual[2]))
        stop_upper = self.brake.distance(speed,(now-fix.captured_ns)*1e-9+wheel_model.max_gap_ns*1e-9)
        transit,_ = margins(pose,self.footprint)
        lower = transit-footprint_uncertainty(pose,fix.bound,self.footprint)-stop_upper
        if lower<=0:
            return self._zero('VISUAL_SWEEP_OR_STOP_MARGIN_INSUFFICIENT')
        if self.phase=='PARK_TRACK':
            self.anchor = fix
            self.odom = wheel_model
            self.odom.initialize(pose,fix.bound,sample)
        return Action(self.phase,cmd,'FRESH_VISUAL_GEOMETRY',(fix.key,),lower,None,stop_upper)

    def _terminal(self,now,sample,fix=None):
        cfg = self.cfg
        if self.odom is None or self.brake is None:
            return self._zero('TERMINAL_ANCHOR_OR_BRAKING_BOUND_UNKNOWN')
        cur = self.odom.update(sample)
        if cur.fault or cur.bound is None or cur.box_in_body is None:
            return self._zero(cur.fault or 'TERMINAL_ODOMETRY_BOUND_UNKNOWN')
        p = cur.box_in_body
        if fix is not None and fix.box is not None:
            # A returning image can veto the estimate. No reset or truth correction.
            b = fix.bound
            if (b is None or fix.captured_ns!=sample.ns
                    or hypot(fix.box.x-p.x,fix.box.y-p.y)>b.position_m+cur.bound.position_m
                    or abs(wrap(fix.box.yaw-p.yaw))>b.yaw_rad+cur.bound.yaw_rad):
                return self._zero('VISUAL_ODOMETRY_DISAGREEMENT')
        progress = self.odom.nominal_path_m
        if now-self.anchor.captured_ns>cfg.max_terminal_ns:
            return self._zero('TERMINAL_TIME_LIMIT')
        if progress+max(0.,p.x)>cfg.max_terminal_m or p.x< -cfg.align_position_m:
            return self._zero('TERMINAL_DISTANCE_LIMIT')
        v = min(cfg.cruise_m_s,max(0.,p.x)/(self.odom.max_gap_ns*1e-9))
        measured = self.odom.forward@sample.speeds
        peak = max(v,hypot(*measured[:2])+self.footprint.radius*abs(measured[2]))
        stop_upper = self.brake.distance(peak,(now-sample.ns)*1e-9+self.odom.max_gap_ns*1e-9)
        future = self.odom.forecast_forward(max(0.,p.x),cfg.cruise_m_s)
        sweep,end = terminal_clearance(cur,future,self.footprint,stop_upper)
        if sweep is None or end is None or min(sweep,end)<=0:
            return self._zero('TERMINAL_SWEEP_OR_STOP_MARGIN_INSUFFICIENT')
        self.phase = 'TERMINAL_ESTIMATE'
        evidence = (self.anchor.key,f'wheels:{sample.ns}')
        if p.x<=cfg.align_position_m:
            self._zero('ESTIMATED_FINAL_POSE_REQUEST_STOP')
            return Action(self.phase,ZERO,self.stop,evidence,sweep,end,stop_upper)
        return Action(self.phase,BodyVelocityCommand(v_x=v,v_y=0.,yaw_rate=0.),'BOUNDED_WHEEL_ESTIMATE',
                      evidence,sweep,end,stop_upper)

    def step(self,now_ns,wheels: WheelSample,fix: VisualFix | None):
        if self.stop:
            return self._zero(self.stop)
        if not self._time_ok(wheels,now_ns):
            if self.odom is not None:
                self.odom.invalidate('CONTROL_WHEEL_OR_CLOCK_INVALID')
            return self._zero('CONTROL_WHEEL_OR_CLOCK_INVALID')
        self.last_wheel,self.last_ns = wheels,now_ns
        if self.opened_ns is None:
            self.opened_ns = now_ns
        if self.phase=='PARK_OBSERVE' and now_ns-self.opened_ns>=self.cfg.observe_deadline_ns:
            return self._zero('PARK_OBSERVE_TIMEOUT')
        if self.phase=='TERMINAL_ESTIMATE':
            if fix is not None and (fix.track!=self.anchor.track or not self._vision_valid(fix,now_ns)):
                return self._zero('CONFLICTING_TERMINAL_VISUAL_EVENT')
            if fix is not None:
                self.previous = fix
            return self._terminal(now_ns,wheels,fix)
        if fix is None:
            if self.phase=='PARK_OBSERVE':
                self.previous = None
                return Action(self.phase,ZERO,'WAIT_FOR_FRESH_TARGET_GEOMETRY',())
            return self._zero('NO_FRESH_TRACKING_FRAME')
        if not self._vision_valid(fix,now_ns):
            return self._zero('STALE_OR_CONFLICTING_VISUAL_EVENT')
        old,self.previous = self.previous,fix
        if self.phase=='PARK_OBSERVE':
            if (old is not None and old.name_and_box_matched and fix.name_and_box_matched and fix.box and old.box
                    and fix.track==old.track and fix.sequence==old.sequence+1
                    and now_ns-old.captured_ns<=self.cfg.max_visual_age_ns
                    and hypot(fix.box.x-old.box.x,fix.box.y-old.box.y)<=self.cfg.align_position_m
                    and abs(wrap(fix.box.yaw-old.box.yaw))<=self.cfg.align_yaw_rad):
                self.proof = (old.key,fix.key)
                self.phase = 'PARK_ALIGN'
            return Action(self.phase,ZERO,'TARGET_SAME_BOX_CONFIRMED' if self.proof else 'WAIT_FOR_MATCHED_PAIR',self.proof)
        if old is None or fix.track!=old.track or fix.sequence!=old.sequence+1:
            return self._zero('BOX_TRACK_CONTINUITY_LOST')
        if fix.box is None:
            if self.phase!='PARK_TRACK' or self.anchor is None or now_ns-self.anchor.captured_ns>self.cfg.max_visual_age_ns:
                return self._zero('PARK_GEOMETRY_LOST')
            return self._terminal(now_ns,wheels)
        if old.box is not None and old.bound is not None and fix.bound is not None:
            dt = (fix.captured_ns-old.captured_ns)*1e-9
            predicted_shift = (self.cfg.cruise_m_s+max(hypot(old.box.x,old.box.y),hypot(fix.box.x,fix.box.y))*self.cfg.turn_rad_s)*dt
            if (hypot(fix.box.x-old.box.x,fix.box.y-old.box.y)>predicted_shift+old.bound.position_m+fix.bound.position_m
                    or abs(wrap(fix.box.yaw-old.box.yaw))>self.cfg.turn_rad_s*dt+old.bound.yaw_rad+fix.bound.yaw_rad):
                return self._zero('VISUAL_BOX_GEOMETRY_JUMP')
        return self._visual_command(fix,now_ns,wheels)


