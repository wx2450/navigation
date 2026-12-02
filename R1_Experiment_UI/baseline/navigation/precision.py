"""Keep V5 navigation and use signed final-displacement identification for braking."""

from math import cos, hypot, sin

from .calibrate import CONTROL_MS, PULSE_CYCLES, SETTLED_SPEED_TOLERANCE_M_S

from .plant import ZERO

from .parking_track import SPEED

from .predictive import PredictivePolicy, reserve

from .run_dynamic_navigation import DynamicPolicy

def choose_pulse(table, remaining_m, delay_travel_m):
    """Return a pulse in m/s, or None when another full-speed tick is needed."""
    goal = remaining_m-delay_travel_m
    if goal <= table[0]["signed_final_m"]:
        return 0.
    for lo, hi in zip(table, table[1:]):
        d0, d1 = lo["signed_final_m"], hi["signed_final_m"]
        if d0 < goal <= d1:
            excess = (goal-d0)/(d1-d0)
            return lo["pulse_speed_m_s"]+excess*(hi["pulse_speed_m_s"]-lo["pulse_speed_m_s"])
    return None

def pulse_settle_ms(table, speed):
    if speed == 0.:
        points = table[:1]
    else:
        points = next((pair for pair in zip(table, table[1:])
                       if pair[0]["pulse_speed_m_s"] < speed <= pair[1]["pulse_speed_m_s"]), table[-2:])
    return max(PULSE_CYCLES*CONTROL_MS+1000-row["threshold_rest_ms"] for row in points)

class TerminalPolicy(PredictivePolicy):
    def __init__(self, *args, table, mode, **kwargs):
        super().__init__(*args, **kwargs)
        self.table = tuple(table)
        self.mode = mode
        self.plan = None
        self.use_v5_terminal = False

    def safety(self, row, command, measured, extra_s=0.):
        pose, age = row["pose_in_box"], row["pose_age"]
        margins = row["estimated_margins_m"]
        active = (measured, command, *self.command_history)
        speed = max(hypot(c.v_x,c.v_y) for c in active)
        spin = max(abs(c.yaw_rate) for c in active)
        bound = reserve(pose, margins, age["path_m"], speed, spin, self.delay_s, self.envelope)
        turn = hypot(self.foot.half_length,self.foot.half_width) * (
            bound["heading_motion_rad"]+extra_s*spin+bound["yaw_allowance_rad"])
        reserve_x, reserve_y = (v+turn for v in bound["xy_allowance_m"])
        travel = bound["travel_m"]+extra_s*speed
        settle = next((b["settle_upper_s"] for b in self.envelope["settle_speed_bands"]
                       if speed<=b["speed_m_s"]), self.envelope["settle_upper_s"])
        bound.update(predicted_side_reserve_m=min(margins[:2])-reserve_y-travel,
                     predicted_far_reserve_m=margins[3]-reserve_x-travel,
                     predicted_near_reserve_m=margins[2]-reserve_x-travel,
                     stop_and_hold_reserve_ms=1000*(self.delay_s+settle+extra_s)+500+CONTROL_MS)
        return bound

    def hold(self, stamp, track, mode):
        self.parking_stop = {"at_ms":stamp.captured_ms, "capture_id":stamp.capture_id, "mode":mode,
                             "estimated_pose_in_box":track["pose_in_box"], "braking":track["braking"],
                             "pose_source":track["pose_source"]}
        self.state = "PARKING_HOLD"
        return ZERO

    def decide(self, road, parking, stamp):
        if self.state != "PARKING_TRACK":
            return super().decide(road, parking, stamp)
        command = DynamicPolicy.decide(self, road, parking, stamp)
        if self.first_fault or not self.track_row or "estimated_margins_m" not in self.track_row:
            return command
        track = self.track_row
        measured = self.kinematics.forward(self.wheel.speed)
        age = track["pose_age"]
        pose = track["pose_in_box"]
        remaining = -pose["x"]
        clock_ms = max(age["wall_ms"],age["sim_ms"])
        near_allowed = self.full_port_candidate is not None
        planned = self.mode == "v6" and not self.use_v5_terminal and track["status"] == "TERMINAL_ODOM_ONLY"
        extra_s = 0.
        pending = None
        stop = self.state == "PARKING_HOLD"
        bound = self.safety(track, command, measured)
        track["braking"] = bound
        bound.update(remaining_m=remaining, method=self.mode)
        if min(bound["predicted_side_reserve_m"], bound["predicted_far_reserve_m"])<=0.:
            return self.stop("V5_BRAKE_ENCLOSURE_UNAVAILABLE")
        if self.plan is not None:
            if (not planned or self.plan["anchor_id"] != track["pose_source"]["capture_id"]
                    or not near_allowed or stamp.captured_ms not in self.plan["remaining_ticks_ms"]):
                return self.stop("V6_PLAN_IDENTITY_OR_CADENCE")
            pending = self.plan
            ticks = pending["remaining_ticks_ms"]
            stop = stamp.captured_ms == ticks[-1]
            if not stop:
                # The inherited center crossing has already passed its geometry
                # gates. Complete the bounded pulse before evaluating the stop.
                if self.state == "PARKING_HOLD":
                    self.state = "PARKING_TRACK"
                    self.parking_stop = None
                command = command.model_copy(update={"v_x":pending["pulse_m_s"],"v_y":0.,"yaw_rate":0.})
                extra_s = CONTROL_MS/1000
        elif planned and near_allowed and not stop:
            wheel = measured.v_x*cos(pose["yaw"])-measured.v_y*sin(pose["yaw"])
            solid = (abs(wheel-self.table[0]["initial_wheel_speed_m_s"])<=SETTLED_SPEED_TOLERANCE_M_S
                     and len(self.command_history)==self.command_history.maxlen
                     and all(c.v_x==SPEED and c.v_y==c.yaw_rate==0. for c in self.command_history))
            broad = self.table[-1]["signed_final_m"]+self.delay_s*SPEED
            if remaining <= broad+SETTLED_SPEED_TOLERANCE_M_S*self.delay_s:
                if not solid:
                    return self.stop("V6_PULSE_STATE_OUTSIDE_IDENTIFIED_DOMAIN")
                delay_travel = self.delay_s*wheel
                pulse = choose_pulse(self.table, remaining, delay_travel)
                if pulse is not None:
                    settle_ms = pulse_settle_ms(self.table, pulse)
                    pending = {"pulse_m_s":pulse, "delay_travel_m":delay_travel,
                               "initial_wheel_projected_m_s":wheel, "remaining_at_plan_m":remaining,
                               "anchor_id":track["pose_source"]["capture_id"], "plan_ms":stamp.captured_ms,
                               "measured_settle_from_plan_ms":settle_ms,
                               "settle_plus_hold_ms":settle_ms+1000*self.delay_s+40+500,
                               "remaining_ticks_ms":[stamp.captured_ms+i*CONTROL_MS for i in range(1,PULSE_CYCLES+1)]}
                    if clock_ms+pending["settle_plus_hold_ms"]>=2000:
                        bound["declined_pulse"] = pending
                        pending = None
                        self.use_v5_terminal = True
                    elif pulse == 0.:
                        stop = True
                    else:
                        command = command.model_copy(update={"v_x":pulse,"v_y":0.,"yaw_rate":0.})
                        extra_s = PULSE_CYCLES*CONTROL_MS/1000
        if pending is not None:
            bound = {**self.safety(track, command, measured, 0. if stop else extra_s),
                     "remaining_m":remaining,"method":self.mode,"plan":pending}
            # Measured from first pulse request through the 40 ms pulse and stabilization.
            # Cadence is checked independently; adding another pulse and tick double counts them.
            bound["stop_and_hold_reserve_ms"] = pending["settle_plus_hold_ms"]-(stamp.captured_ms-pending["plan_ms"])
            track["braking"] = bound
        reserve_ms = bound["stop_and_hold_reserve_ms"]
        if planned and self.plan is None and pending is None and clock_ms+reserve_ms>=2000:
            self.use_v5_terminal = True
        if self.use_v5_terminal:
            # If a full calibrated pulse cannot fit, retain V5's already
            # qualified stop choice on this same observation; do not extend the lease.
            forward = max(0., measured.v_x*cos(pose["yaw"])-measured.v_y*sin(pose["yaw"]))
            point = forward*(self.delay_s+self.envelope["coast_forward_s"])
            bound.update(method="v5_fallback", point_stop_m=point)
            stop |= near_allowed and remaining<=point+max(.00010,.010*forward)
        if min(bound["predicted_side_reserve_m"],bound["predicted_far_reserve_m"])<=0.:
            return self.stop("V6_PULSE_ENCLOSURE_UNAVAILABLE")
        if (stop or pending is not None) and bound["predicted_near_reserve_m"]<=0.:
            return self.stop("V5_NEAR_EDGE_REST_ENCLOSURE_UNAVAILABLE")
        if (track["status"] == "TERMINAL_ODOM_ONLY" and clock_ms+reserve_ms>=2000
                and (not stop or (self.mode == "v6" and not self.use_v5_terminal))):
            return self.stop("V5_TERMINAL_BRAKE_TIME_RESERVE")
        if stop:
            stop_mode = "V5_GUARDED_FALLBACK" if self.use_v5_terminal else "V6_CALIBRATED_PULSE" if pending else "REACTIVE_ZERO"
            return self.hold(stamp, track, stop_mode)
        if pending is not None:
            self.plan = pending
        elif (self.mode == "reactive" or self.use_v5_terminal) and remaining<.004 and clock_ms+reserve_ms+100<2000:
            # Hold V5's terminal speed cap fixed for the zero-trigger ablation.
            cap = max(.006,remaining/(self.delay_s+.055))
            if abs(command.v_x)>cap:
                command = command.model_copy(update={"v_x":cap})
        return command


