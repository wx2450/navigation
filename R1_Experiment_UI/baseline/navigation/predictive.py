"""Encoder-based projected stopping and measured-development clearance reserves."""

from collections import deque

from math import cos, hypot, pi, sin

from .plant import ZERO

from .navigator import angle

from .run_dynamic_navigation import DynamicPolicy

from .contracts import BodyVelocityCommand

def reserve(car, margins, path_m, speed, yaw_rate, delay_s, envelope):
    exposure=delay_s+envelope["coast_upper_s"]+.020
    travel=exposure*speed
    e_xy=tuple(q+path_m*envelope["encoder_path_fraction"] for q in envelope["visual_error_m"])
    e_yaw=envelope["visual_yaw_error_rad"]+(envelope["encoder_yaw_error_rad"] if path_m else 0.)
    return {"travel_m":travel,"heading_motion_rad":exposure*yaw_rate,
            "xy_allowance_m":e_xy,"yaw_allowance_rad":e_yaw,
            "heading_rad":car["yaw"],"nominal_inner_box_margins":margins}

class PredictivePolicy(DynamicPolicy):
    def __init__(self,*args,condition,envelope,rate_guard,**kwargs):
        super().__init__(*args,**kwargs)
        self.kinematics=args[-1]
        self.delay_s=condition.delay_ms/1000
        self.rate_guard=rate_guard
        self.envelope=envelope
        self.command_history=deque(maxlen=4)
        self.braking=None

    def dispatched(self, command):
        self.command_history.append(command)

    def decide(self, road, parking, stamp):
        shaped=self.delay_s or self.rate_guard
        if shaped and self.state=="RECENTER" and abs(self.layout.branch_x-self.pose.x)<=.00015:
            if self.rest_ms<20:
                return ZERO
            self.state="ACQUIRE_BRANCH"
        command=super().decide(road,parking,stamp)
        if self.first_fault:
            return command
        if shaped and self.state in ("APPROACH","TO_PIVOT","TURN","RECENTER"):
            # Avoid proportional targets effectively placed behind a delayed
            # actuator during the last approach, yaw and recenter increments.
            horizon=(.13 if self.rate_guard else .06)+self.delay_s
            if self.state=="TURN" and self.lock:
                desired=pi/2 if self.lock["direction"]=="LEFT" else -pi/2
                speed=min(abs(command.yaw_rate),abs(angle(desired,self.pose.yaw))/horizon)
                return BodyVelocityCommand(v_x=0.,v_y=0.,yaw_rate=(speed if command.yaw_rate>=0 else -speed))
            if self.state=="RECENTER":
                speed=min(abs(command.v_y),abs(self.layout.branch_x-self.pose.x)/horizon)
                return BodyVelocityCommand(v_x=0.,v_y=(speed if command.v_y>=0 else -speed),yaw_rate=command.yaw_rate)
            goal=self.layout.pivot if self.lock else self.layout.station
            return command.model_copy(update={"v_x":min(command.v_x,max(0.,goal-self.pose.x)/horizon)})
        track=self.track_row
        if not track or "estimated_margins_m" not in track:
            return command
        p=track["pose_in_box"]
        age=track["pose_age"]
        distances=track["estimated_margins_m"]
        measured=self.kinematics.forward(self.wheel.speed)
        active=(measured,command,*self.command_history)
        speed=max(hypot(row.v_x,row.v_y) for row in active)
        spin=max(abs(row.yaw_rate) for row in active)
        info=reserve(p,distances,age["path_m"],speed,spin,self.delay_s,self.envelope)
        turn_pad=hypot(self.foot.half_length,self.foot.half_width)*(info["heading_motion_rad"]+info["yaw_allowance_rad"])
        side_pad=info["xy_allowance_m"][1]+turn_pad
        forward_pad=info["xy_allowance_m"][0]+turn_pad
        coast=info["travel_m"]
        forward=max(0., measured.v_x*cos(p["yaw"])-measured.v_y*sin(p["yaw"]))
        point=forward*(self.delay_s+self.envelope["coast_forward_s"])
        remaining=-p["x"]
        settle=next((b["settle_upper_s"] for b in self.envelope["settle_speed_bands"]
                     if speed<=b["speed_m_s"]),self.envelope["settle_upper_s"])
        end_upper=1000*(self.delay_s+settle)+500+20
        info.update(point_stop_m=point,remaining_m=remaining, predicted_side_reserve_m=min(distances[:2])-side_pad-coast,
                    predicted_far_reserve_m=distances[3]-forward_pad-coast,
                    predicted_near_reserve_m=distances[2]-forward_pad-coast,
                    stop_and_hold_reserve_ms=end_upper)
        track["braking"]=info
        if min(info["predicted_side_reserve_m"],info["predicted_far_reserve_m"])<=0.:
            return self.stop("V5_BRAKE_ENCLOSURE_UNAVAILABLE")
        stop_now=self.state=="PARKING_HOLD" or (
            remaining<=point+max(.00010,.010*forward) and self.full_port_candidate is not None)
        if stop_now:
            if info["predicted_near_reserve_m"]<=0.:
                return self.stop("V5_NEAR_EDGE_REST_ENCLOSURE_UNAVAILABLE")
            self.parking_stop={"at_ms":stamp.captured_ms,"capture_id":stamp.capture_id,
                               "mode":"PREDICTIVE_BRAKE","estimated_pose_in_box":p,"braking":info,
                               "pose_source":track["pose_source"]}
            self.braking=self.parking_stop
            self.state="PARKING_HOLD"
            return ZERO
        if track["status"]=="TERMINAL_ODOM_ONLY" and max(age["sim_ms"],age["wall_ms"])+end_upper>=2000:
            return self.stop("V5_TERMINAL_BRAKE_TIME_RESERVE")
        if remaining<.004 and max(age["sim_ms"], age["wall_ms"])+end_upper+100 < 2000:
            cap=max(.006,remaining/(self.delay_s+.055))
            if abs(command.v_x)>cap:
                return command.model_copy(update={"v_x":cap})
        return command


