"""Continue the V1 DEVELOPMENT route from its first named parking observation."""

from dataclasses import asdict

from math import cos, hypot, pi, sin

from time import perf_counter_ns

from types import SimpleNamespace

from PIL import Image

from .navigator import Navigator, PERIOD_S, Pose, SIDE, ZERO, angle, clip

from .parking_track import FRAME_MS, Optics, ParkingTrack, SPEED, rotate

from .control_shadow import edge_margin

from .contracts import BodyVelocityCommand

class ParkingNavigator(Navigator):
    def __init__(self, *args, footprint_bounds, **kwargs):
        super().__init__(*args, **kwargs)
        xmin, ymin, xmax, ymax = footprint_bounds
        if xmin != -xmax or ymin != -ymax:
            raise ValueError("Development control requires the symmetric frozen footprint")
        spec = self.parking.spec
        self.foot = SimpleNamespace(half_length=xmax, half_width=ymax,
                                    box_half_length=spec.length_m/2, box_half_width=spec.width_m/2)
        self.optics = Optics(self.parking)
        self.tracker = ParkingTrack(self.run_id, self.target, self.optics)
        self.path_m = 0.
        self.live_generation = self.run_id
        self.full_port_candidate = self.parking_stop = None

    def encoder(self, wheel):
        before = self.pose
        super().encoder(wheel)
        self.path_m += hypot(self.pose.x-before.x, self.pose.y-before.y)

    def frame(self, rgb, sim_ms, capture_ns, *, clock_ns=perf_counter_ns):
        self.rgb, self.capture_ns, self.clock_ns = rgb, capture_ns, clock_ns
        self.track_row = self.near_before_track = None
        command, evidence = super().frame(rgb, sim_ms, capture_ns, clock_ns=clock_ns)
        consumed = clock_ns()
        evidence["consume_ns"] = consumed
        evidence["tracker"] = self.track_row
        evidence["near_edge_before_track"] = self.near_before_track
        if not 0 <= consumed-capture_ns <= FRAME_MS*1_000_000:
            command = self.stop("DEVELOPMENT_RGB_WALL_AGE")
        evidence.update(state=self.state, first_fault=self.first_fault)
        return command, evidence

    def decide(self, road, parking, stamp):
        if self.live_generation != self.run_id:
            return self.stop("DEVELOPMENT_TASK_GENERATION_REVOKED")
        if self.state != "PARKING_TRACK":
            command = super().decide(road, parking, stamp)
            if parking and parking.box:
                self.near_before_track = self.optics.near_edge(
                    self.rgb, Pose(*parking.box.center_body, parking.box.heading_body_rad))
            if self.state != "PARKING_OBSERVE":
                return command
            self.state = "PARKING_TRACK"
        else:
            parking = self.parking.inspect(Image.fromarray(self.rgb), self.target)
        car, row = self.tracker.update(self.live_generation, stamp, self.capture_ns, self.rgb, parking,
                                       self.pose, self.path_m, clock=self.clock_ns)
        row["label_observed"], row["label_reason"] = parking.observed, parking.reason
        self.track_row = row
        if row["status"] == "UNKNOWN":
            return self.stop(row["reason"])
        if car is None:
            if stamp.captured_ms-self.parking_observation["at_ms"] > FRAME_MS:
                return self.stop("NAMED_PARKING_ACQUISITION_TIMEOUT")
            return ZERO

        direction = self.lock["direction"]
        side = SIDE[direction]
        heading = angle(self.pose.yaw, side*pi/2)
        if abs(heading) > .13 or abs(self.pose.x-self.layout.branch_x) > .030:
            return self.stop("PARKING_OUTSIDE_NOMINAL_BRANCH_TUBE")
        # Odometric estimate of the rear edge. Scoring recalculates full polygon
        # containment from independent native ground truth.
        support = self.foot.half_length*abs(cos(heading))+self.foot.half_width*abs(sin(heading))
        rear = side*self.pose.y-support
        row["branch_rear_odom_m"] = rear
        corridor = road["corridor"]
        if corridor and abs(angle(corridor["heading_rad"], -car.yaw)) > .13:
            return self.stop("BOX_ROAD_HEADING_CONFLICT")
        if rear >= self.layout.branch_port and self.full_port_candidate is None:
            self.full_port_candidate = {"capture_id": stamp.capture_id, "at_ms": stamp.captured_ms,
                                        "rear_odom_m": rear, "source": "ODOM_PUBLIC_FOOTPRINT_AND_NOMINAL_PORT"}
        if abs(car.y) > .018 or abs(car.yaw) > .065:
            return self.stop("PARKING_ALIGNMENT_OUTSIDE_DEVELOPMENT_TUBE")
        remaining = -car.x
        margins = edge_margin(car, self.foot)
        row["estimated_margins_m"] = margins
        if min(margins[0], margins[1], margins[3]) <= 0:
            return self.stop("PARKING_ESTIMATED_SIDE_OR_FAR_LINE")
        if remaining <= 1e-8:
            if remaining < -.002 or min(margins) <= 0 or self.full_port_candidate is None:
                return self.stop("PARKING_TERMINAL_ESTIMATE_UNSAFE")
            self.parking_stop = {"at_ms": stamp.captured_ms, "capture_id": stamp.capture_id,
                                 "estimated_pose_in_box": asdict(car), "estimated_margins_m": margins,
                                 "mode": row["status"], "pose_source": row["pose_source"]}
            self.state = "PARKING_HOLD"
            return ZERO

        if row["status"] == "FUSED_FULL":
            # Side/yaw corrections are tied to freshly supported geometry.
            # Slow or pause longitudinal travel for substantial initial alignment.
            yaw = clip(-3*car.yaw, .12)
            lateral = clip(-3*car.y, .008)
            speed = min(SPEED, remaining/PERIOD_S)
            if abs(car.y) > .006 or abs(car.yaw) > .025:
                speed = 0.
            vx, vy = rotate(speed, lateral, -car.yaw)
            return BodyVelocityCommand(v_x=vx, v_y=vy, yaw_rate=yaw)
        # With cropped sides, preserve all three old axis sources. No raw bar
        # movement can produce a lateral or yaw correction.
        vx = min(SPEED, remaining/(PERIOD_S*cos(car.yaw)))
        return BodyVelocityCommand(v_x=vx, v_y=0., yaw_rate=0.)


