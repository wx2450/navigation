"""Select a measured, deadline-feasible joint-disturbance brake sequence."""

from math import cos, hypot, sin

from .bench_v7 import CONTROL_MS, taper_schedule

from .parking_track import HOLD_MS, SPEED, TERMINAL_M, TERMINAL_MS

from .plant import ZERO

from .precision import SETTLED_SPEED_TOLERANCE_M_S, TerminalPolicy

from .run_dynamic_navigation import DynamicPolicy

EMPIRICAL_MARGIN_MS = 40

def invert(table, remaining, speed_scale):
    """Interpolate inside one measured bracket; never extrapolate."""
    goal = remaining/speed_scale
    for lo, hi in zip(table,table[1:]):
        a,b = lo["signed_final_m"],hi["signed_final_m"]
        if a < goal <= b:
            fraction = (goal-a)/(b-a)
            speed = lo["pulse_speed_m_s"]+fraction*(hi["pulse_speed_m_s"]-lo["pulse_speed_m_s"])
            return speed,max(lo["settle_from_plan_ms"],hi["settle_from_plan_ms"]),max(lo["peak_m"],hi["peak_m"])
    return None

def candidates(profiles, remaining, age_ms, measured_m_s):
    proposals = []
    for shape, ticks, table in profiles:
        measured_anchor = table[0]["initial_along_m_s"]
        if abs(measured_m_s-measured_anchor)>SETTLED_SPEED_TOLERANCE_M_S:
            continue
        result = invert(table, remaining, measured_m_s/measured_anchor)
        if result is None:
            continue
        speed, settle, peak = result
        sequence = taper_schedule(ticks,speed) if shape=="taper" else (speed,)*ticks
        proposals.append({"shape":shape, "speed_m_s":sequence, "bench_settle_ms":settle,
                          "bench_peak_m":peak, "estimate_wheel_m_s":measured_m_s,
                          "reserve_ms":settle+EMPIRICAL_MARGIN_MS+HOLD_MS,
                          "slack_ms":TERMINAL_MS-age_ms-settle-EMPIRICAL_MARGIN_MS-HOLD_MS})
    return sorted(proposals,key=lambda p:(-p["slack_ms"],len(p["speed_m_s"]),p["shape"]))

class TerminalV7(TerminalPolicy):
    def __init__(self,*args,profiles,**kwargs):
        super().__init__(*args,**kwargs)
        self.profiles = profiles
        self.committed = None

    def decide(self, road, parking, stamp):
        if not self.profiles or self.state != "PARKING_TRACK":
            return super().decide(road,parking,stamp)
        command = DynamicPolicy.decide(self,road,parking,stamp)
        row = self.track_row
        if self.first_fault or not row or "estimated_margins_m" not in row:
            return command
        measured = self.kinematics.forward(self.wheel.speed)
        p,age,anchor = row["pose_in_box"],row["pose_age"],row["pose_source"]["capture_id"]
        elapsed = max(age["wall_ms"],age["sim_ms"])
        remaining = -p["x"]
        projected = measured.v_x*cos(p["yaw"])-measured.v_y*sin(p["yaw"])
        bound = self.safety(row,command,measured)
        row["braking"] = bound
        terminal = row["status"]=="TERMINAL_ODOM_ONLY"
        near_allowed = self.full_port_candidate is not None
        if min(bound["predicted_side_reserve_m"],bound["predicted_far_reserve_m"])<=0.:
            return self.stop("V5_BRAKE_ENCLOSURE_UNAVAILABLE")
        if row["status"]=="FUSED_FULL":
            # Planning starts on a genuine RGB fix. A forecast never authorizes
            # a pulse across an anchor change; current telemetry requalifies it.
            travel_speed = self.profiles[0][2][0]["initial_along_m_s"]
            reaches = [{"shape":shape,"ticks":ticks,
                        "earliest_simulation_lead_ms":max(0.,(remaining-table[-1]["signed_final_m"])*1000/travel_speed)}
                       for shape,ticks,table in self.profiles]
            bound["visual_preview"] = {"anchor":anchor,"remaining_m":remaining,"family":reaches}
        if self.committed:
            plan = self.committed
            delta = stamp.captured_ms-plan["start_ms"]
            slot, offset = divmod(delta,CONTROL_MS)
            if (not terminal or anchor!=plan["anchor"] or not near_allowed or offset
                    or not 1<=slot<=len(plan["speed_m_s"])):
                return self.stop("V7_PLAN_IDENTITY_OR_CADENCE")
            return self.follow(row,command,measured,stamp,plan,slot,elapsed)
        if terminal and near_allowed and not self.use_v5_terminal and self.state!="PARKING_HOLD":
            stable = len(self.command_history)==self.command_history.maxlen and all(
                c.v_x==SPEED and c.v_y==c.yaw_rate==0. for c in self.command_history)
            if stable:
                plans = candidates(self.profiles,remaining,elapsed,projected)
                bound["considered"] = plans
                for plan in plans:
                    if plan["slack_ms"]<=0.:
                        continue
                    full = self.plan_bound(row,command,measured,plan,len(plan["speed_m_s"]))
                    if self.clearance_ready(full,age):
                        plan.update(start_ms=stamp.captured_ms,anchor=anchor,remaining_m=remaining)
                        self.committed = plan
                        return self.follow(row,command,measured,stamp,plan,0,elapsed)
        stop = self.state=="PARKING_HOLD"
        if terminal:
            # Preserve the already qualified legacy exit if no measured plan
            # fits; never carry an active plan through this fallback.
            point = max(0.,projected)*(self.delay_s+self.envelope["coast_forward_s"])
            bound.update(method="V7_NO_FEASIBLE_PULSE",remaining_m=remaining,point_stop_m=point)
            stop |= near_allowed and remaining<=point+max(.00010,.010*max(0.,projected))
            if not stop and elapsed+bound["stop_and_hold_reserve_ms"]>=TERMINAL_MS:
                return self.stop("V5_TERMINAL_BRAKE_TIME_RESERVE")
        if stop:
            if bound["predicted_near_reserve_m"]<=0.:
                return self.stop("V5_NEAR_EDGE_REST_ENCLOSURE_UNAVAILABLE")
            return self.hold(stamp,row,"V7_GUARDED_FALLBACK")
        return command

    def plan_bound(self,row,command,measured,plan,ticks_left):
        speed = max(hypot(c.v_x,c.v_y) for c in (measured,command,*self.command_history))
        future_s = ticks_left*CONTROL_MS/1000
        bound = self.safety(row,command,measured,future_s)
        whole = max(plan["bench_peak_m"],bound["travel_m"]+future_s*speed)
        additional = max(0.,whole-bound["travel_m"]-future_s*speed)
        for side in ("side","near","far"):
            bound[f"predicted_{side}_reserve_m"] -= additional
        bound.update(total_travel_m=whole,method="V7_MEASURED_SEQUENCE",plan=plan)
        return bound

    @staticmethod
    def clearance_ready(bound,age):
        return (min(bound[f"predicted_{side}_reserve_m"] for side in ("side","near","far"))>0.
                and age["path_m"]+bound["total_travel_m"]<TERMINAL_M)

    def follow(self,row,command,measured,stamp,plan,slot,elapsed):
        ticks_left = len(plan["speed_m_s"])-slot
        staged = (command.model_copy(update={"v_x":plan["speed_m_s"][slot],"v_y":0.,"yaw_rate":0.})
                  if ticks_left else ZERO)
        bound = self.plan_bound(row,staged,measured,plan,ticks_left)
        bound["stop_and_hold_reserve_ms"] = plan["reserve_ms"]-slot*CONTROL_MS
        row["braking"] = bound
        if elapsed+bound["stop_and_hold_reserve_ms"]>=TERMINAL_MS:
            return self.stop("V7_COMMITTED_TIME_RESERVE")
        if not self.clearance_ready(bound,row["pose_age"]):
            return self.stop("V7_COMMITTED_DISTANCE_OR_CLEARANCE")
        if not ticks_left:
            return self.hold(stamp,row,"V7_MEASURED_EARLY_SEQUENCE")
        if self.state=="PARKING_HOLD":
            self.state = "PARKING_TRACK"
            self.parking_stop = None
        return staged


