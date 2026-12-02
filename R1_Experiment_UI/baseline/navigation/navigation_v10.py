"""Targeted V9 adaptations using only current RGB, encoders and public geometry."""

from dataclasses import asdict

from statistics import median

from PIL import Image

from .scenario import Pose

from .navigation_v9 import RoutePolicy

from .navigator import angle

from .plant import ZERO

from .robust_navigation import (
    LANE_POSITION_DEADBAND_M, LANE_YAW_DEADBAND_RAD, REGISTRATION_DEADLINE_MS,
    STATIONARY_REGISTRATION_FRAMES, fit_registration_tapes, road_relative_pose,
)

class RobustRoute(RoutePolicy):
    """Register a stationary approach and open a fresh window after handoff."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.registration = None
        self.registration_views = []
        self.cue_context = None

    def cross_cue(self, rgb, pose):
        support = super().cross_cue(rgb,pose)
        if min(support)>=.60 or self.cue_context is None:
            return support
        corridor,evidence = self.cue_context
        if (not corridor or corridor["source"]!="BLACK_TAPE"
                or not .27<=corridor["width_m"]<=.33 or corridor["rms_m"]>.003):
            return support
        y,yaw = road_relative_pose(corridor)
        if abs(y-pose.y)>.020 or abs(angle(yaw,pose.yaw))>.040:
            return support
        revised = super().cross_cue(rgb,Pose(pose.x,y,yaw))
        evidence["cross_projection"] = {
            "source":corridor["source"], "odometry_support":support, "vision_support":revised,
            "vision_lateral_m":y, "vision_yaw_rad":yaw, "odometry_x_m":pose.x,
        }
        return revised

    def register(self, stamp, road, evidence):
        if self.wheel is None or self.path_m > .00002 or max(map(abs,self.wheel.speed)) > .01:
            return self.stop("V10_REGISTRATION_MOVING")
        if road["corridor_conflict"]:
            return self.stop("RGB_CORRIDOR_CONFLICT")
        corridor = road["corridor"]
        if not corridor or corridor["source"]=="AMBER_SILHOUETTE":
            limit = -self.local_pose().x-self.half_road-.020
            corridor = fit_registration_tapes(self.rgb,self.ground,limit)
        if corridor and .27<=corridor["width_m"]<=.33:
            y,yaw = road_relative_pose(corridor)
            if abs(y)>.024 or abs(yaw)>.12:
                return self.stop("V10_REGISTRATION_OUTSIDE_APPROACH_TUBE")
            self.registration_views.append((stamp.capture_id,y,yaw))
        else:
            self.registration_views.clear()
        evidence["registration"] = {"status":"WAITING_NO_MOTION", "support":len(self.registration_views)}
        if len(self.registration_views)<STATIONARY_REGISTRATION_FRAMES:
            if stamp.captured_ms>=REGISTRATION_DEADLINE_MS:
                return self.stop("V10_REGISTRATION_UNOBSERVED")
            return ZERO
        ids,offsets,headings = zip(*self.registration_views)
        if max(offsets)-min(offsets)>.003 or max(headings)-min(headings)>.020:
            return self.stop("V10_REGISTRATION_INCONSISTENT")
        y,yaw = median(offsets),median(headings)
        nominal = abs(y)<=LANE_POSITION_DEADBAND_M and abs(yaw)<=LANE_YAW_DEADBAND_RAD
        # A straight road cannot measure station x. The published spawn x stays
        # fixed. Found body axes represent encoder origin relative to the road.
        self.pose = Pose(self.pose.x,0. if nominal else y,0. if nominal else yaw)
        self.registration = {"status":"REGISTERED","capture_ids":ids,"observed_y_m":y,
                             "observed_yaw_rad":yaw,"deadband":nominal,
                             "retained_pose":asdict(self.pose),"tape":corridor}
        evidence["registration"] = self.registration
        return self.v9_step(stamp,road,evidence)

    def v9_step(self, stamp, road, evidence):
        old = self.cue_context
        self.cue_context = (road["corridor"],evidence)
        try:
            return super().step_route(stamp,road,evidence)
        finally:
            self.cue_context = old

    def step_route(self, stamp, road, evidence):
        if self.first_fault:
            return ZERO
        if self.registration is None:
            return self.register(stamp,road,evidence)
        if (not road["corridor_conflict"] and self.state=="APPROACH" and self.crossings
                and self.crossings[-1]["next_node"]==self.node.name and self.current_lock is None):
            pose=self.local_pose()
            # Same spatial paper crop as V9. At the old opening, archived
            # shifted paper quads were already clipped or outside that crop.
            if -.460<=pose.x<-.385 and abs(pose.y)<=.030 and abs(pose.yaw)<=.15:
                query,papers=self.crop_papers(self.target,Image.fromarray(self.rgb),pose)
                evidence["recognition"] = {"query":query,"papers":papers,"window":"AFTER_HANDOFF_EARLY"}
                event,fault=self.sign.observe(stamp,papers,query,self.sign_reader.min_paper_coverage)
                if fault:
                    return self.stop(fault)
                if event:
                    gate=next((g for g in self.node.gates if g.direction==event["direction"]),None)
                    if gate is None:
                        return self.stop("DIRECTION_UNAVAILABLE_AT_NODE")
                    self.active_gate,self.current_lock=gate,event
                    self.decisions.append({**event,"node":self.node.name,"node_kind":self.node.kind})
                    self.state="TO_CENTER"
        return self.v9_step(stamp,road,evidence)


