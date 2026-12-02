"""Offline wheel-increment estimator. It accepts no world-pose corrections."""

from dataclasses import dataclass

from math import atan2, cos, hypot, isfinite, pi, sin

import numpy as np

@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float

@dataclass(frozen=True)
class ErrorBound:
    position_m: float
    yaw_rad: float

    def __post_init__(self):
        if not all(isfinite(v) and v>=0 for v in (self.position_m,self.yaw_rad)):
            raise ValueError('invalid pose uncertainty')

@dataclass(frozen=True)
class WheelSample:
    ns: int
    angles: tuple[float,float,float,float]
    speeds: tuple[float,float,float,float]

@dataclass(frozen=True)
class WheelError:
    relative_scale: tuple[float,float,float,float]
    increment_rad: tuple[float,float,float,float]
    slip_m_s: float
    drift_rad_s: float

    def __post_init__(self):
        if (len(self.relative_scale)!=4 or len(self.increment_rad)!=4
                or not all(isfinite(v) and v>=0 for v in (*self.relative_scale,*self.increment_rad,self.slip_m_s,self.drift_rad_s))):
            raise ValueError('need finite, nonnegative per-wheel and unmodeled-motion bounds')

@dataclass(frozen=True)
class Estimate:
    ns: int
    robot_in_anchor: Pose | None
    box_in_body: Pose | None
    bound: ErrorBound | None
    fault: str | None

    def intervals(self):
        if self.box_in_body is None or self.bound is None:
            return None
        p,b = self.box_in_body,self.bound
        return {'forward_m':[p.x-b.position_m,p.x+b.position_m],
                'lateral_m':[p.y-b.position_m,p.y+b.position_m],
                'yaw_rad_unwrapped_around_nominal':[p.yaw-b.yaw_rad,p.yaw+b.yaw_rad]}

def wrap(theta):
    return atan2(sin(theta),cos(theta))

def chord(radius,angle):
    return 2*radius*sin(min(pi,abs(angle))/2)

def rotate(x,y,angle):
    c,s = cos(angle),sin(angle)
    return c*x-s*y,s*x+c*y

class ParkingOdometry:
    def __init__(self,kinematics,*,max_gap_ns,wheel_speed_limit,consistency_rad_s,model: WheelError | None):
        if (type(max_gap_ns) is not int or max_gap_ns<=0 or not isfinite(wheel_speed_limit) or wheel_speed_limit<=0
                or not isfinite(consistency_rad_s) or consistency_rad_s<0):
            raise ValueError('invalid sample timing or wheel validation limits')
        self.forward,self.inverse = kinematics.forward_matrix,kinematics.inverse_matrix
        self.max_gap_ns,self.wheel_limit,self.consistency = max_gap_ns,wheel_speed_limit,consistency_rad_s
        self.model = model
        self.sample = self.anchor = self.anchor_bound = None
        self.robot = Pose(0.,0.,0.)
        self.odom_bound = ErrorBound(0.,0.)
        self.nominal_path_m = 0.
        self.fault = None

    def _valid(self,sample):
        return (type(sample.ns) is int and sample.ns>=0 and len(sample.angles)==len(sample.speeds)==4
                and all(map(isfinite,(*sample.angles,*sample.speeds)))
                and max(map(abs,sample.speeds))<=self.wheel_limit+self.consistency)

    def initialize(self,box_relative: Pose,anchor_bound: ErrorBound | None,sample: WheelSample):
        if self.sample is not None or self.fault is not None:
            raise RuntimeError('use a new session after a completed or failed anchor')
        if not self._valid(sample) or not all(map(isfinite,(box_relative.x,box_relative.y,box_relative.yaw))):
            return self.invalidate('INVALID_ANCHOR_SAMPLE')
        self.anchor,self.anchor_bound,self.sample = box_relative,anchor_bound,sample
        return self.estimate()

    def invalidate(self,reason):
        self.fault = self.fault or reason
        return self.estimate()

    def _relative(self,robot,bound):
        x,y = rotate(self.anchor.x-robot.x,self.anchor.y-robot.y,-robot.yaw)
        pose = Pose(x,y,wrap(self.anchor.yaw-robot.yaw))
        if self.anchor_bound is None or self.model is None:
            return pose,None
        error = ErrorBound(self.anchor_bound.position_m+bound.position_m+chord(hypot(x,y),bound.yaw_rad),
                           self.anchor_bound.yaw_rad+bound.yaw_rad)
        return pose,error

    def estimate(self):
        ns = self.sample.ns if self.sample is not None else 0
        if self.fault or self.anchor is None:
            return Estimate(ns,None,None,None,self.fault or 'NOT_INITIALIZED')
        box,bound = self._relative(self.robot,self.odom_bound)
        return Estimate(ns,self.robot,box,bound,None)

    def _integrate(self,robot,bound,delta,dt):
        dx,dy,dtheta = self.forward@delta
        a = np.sinc(dtheta/pi)
        b = .5*dtheta*np.sinc(dtheta/(2*pi))**2
        ux,uy = rotate(a*dx-b*dy,b*dx+a*dy,robot.yaw)
        pose = Pose(robot.x+float(ux),robot.y+float(uy),robot.yaw+float(dtheta))
        if self.model is None:
            return pose,bound
        m = self.model
        wheels = np.asarray(m.relative_scale)*np.abs(delta)+m.increment_rad
        ex,ey,e_theta = np.abs(self.forward)@wheels
        yaw_growth = e_theta+m.drift_rad_s*dt
        position_growth = hypot(ex,ey)+m.slip_m_s*dt+chord(hypot(dx,dy),bound.yaw_rad+yaw_growth)
        return pose,ErrorBound(bound.position_m+position_growth,bound.yaw_rad+yaw_growth)

    def update(self,sample: WheelSample):
        if self.fault:
            return self.estimate()
        if self.sample is None or not self._valid(sample):
            return self.invalidate('WHEEL_SAMPLE_INVALID')
        dt_ns = sample.ns-self.sample.ns
        if not 0<dt_ns<=self.max_gap_ns:
            return self.invalidate('WHEEL_CLOCK_OR_GAP')
        dt = dt_ns*1e-9
        delta = np.asarray(sample.angles)-self.sample.angles
        rate = delta/dt
        lo = np.minimum(sample.speeds,self.sample.speeds)-self.consistency
        hi = np.maximum(sample.speeds,self.sample.speeds)+self.consistency
        residual = rate-self.inverse@(self.forward@rate)
        if np.any((rate<lo) | (rate>hi)) or np.max(np.abs(residual))>self.consistency:
            return self.invalidate('WHEEL_ANGLE_RATE_OR_CONSISTENCY')
        self.nominal_path_m += hypot(*(self.forward@delta)[:2])
        self.robot,self.odom_bound = self._integrate(self.robot,self.odom_bound,delta,dt)
        self.sample = sample
        return self.estimate()

    def forecast_forward(self,distance,speed):
        if self.fault or self.anchor is None or self.model is None or self.anchor_bound is None:
            return None
        if not isfinite(distance) or not isfinite(speed) or distance<0 or speed<=0:
            raise ValueError('forecast requires finite forward distance and positive speed')
        if distance==0:
            return self.estimate()
        seconds = distance/speed
        steps = int(np.ceil(seconds/(self.max_gap_ns*1e-9)))
        delta = self.inverse@np.array([distance/steps,0.,0.])
        robot,bound = self.robot,self.odom_bound
        for _ in range(steps):
            robot,bound = self._integrate(robot,bound,delta,seconds/steps)
        box,error = self._relative(robot,bound)
        start_radius = hypot(self.anchor.x-self.robot.x,self.anchor.y-self.robot.y)
        # A straight nominal segment's maximum distance to the anchor box is at an endpoint.
        radius = max(start_radius,hypot(box.x,box.y))
        error = ErrorBound(self.anchor_bound.position_m+bound.position_m+chord(radius,bound.yaw_rad),error.yaw_rad)
        return Estimate(self.sample.ns,robot,box,error,None)


