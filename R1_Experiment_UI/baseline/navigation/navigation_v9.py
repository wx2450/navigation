"""Per-junction RGB decisions, encoder transit, and reusable 2 ms parking."""

from dataclasses import asdict,replace

from math import cos,pi,sin

from time import perf_counter_ns

import numpy as np

from PIL import Image

from .scenario import BAY_M,DIRECTIONS,ROOT,SIGN_X_M

from .fusion import Pose

from .navigator import Layout,angle,clip,inputs,interrupted_tape_pair,transverse_bands

from .parking_track import ParkingTrack,rotate

from .plant import ZERO

from .terminal_v7 import TerminalV7

from .vision_adapter import CaptureStamp,iou,same_paper,visible_shape

from .contracts import BodyVelocityCommand

def command(x=0.,y=0.,yaw=0.):
    return BodyVelocityCommand(v_x=x,v_y=y,yaw_rate=yaw)

class SignWindow:
    """Two consecutive, associated observations of the current node's paper."""

    def __init__(self,generation,target,settings):
        self.generation,self.target,self.settings = generation,target,settings
        self.previous = None
        self.last = None
        self.direction = None

    def observe(self,stamp,papers,query,allowed):
        if stamp.stream_id!=self.generation:
            return None,"V9_WRONG_NODE_GENERATION"
        if self.last and (stamp.sequence<=self.last.sequence or stamp.captured_ms<=self.last.captured_ms):
            return None,"V9_OBSERVATION_REDELIVERY"
        self.last = stamp
        if query["reason"]=="DUPLICATE_TARGET":
            return None,"CONFLICTING_TARGET_PAPERS"
        direction = query["direction"]
        shape = None
        if direction!="UNKNOWN" and same_paper(query,papers,self.target,allowed):
            paper = next(p for p in papers if p["paper_id"]==query["paper_id"])
            shape = visible_shape(paper["visible_polygon"])
        if shape is None:
            self.previous = None
            return None,None
        if self.direction is not None and direction!=self.direction:
            return None,"DIRECTION_CONFLICT"
        self.direction = direction
        prior = self.previous
        self.previous = (stamp,shape)
        if (prior and stamp.sequence==prior[0].sequence+1
                and 0<stamp.captured_ms-prior[0].captured_ms<=self.settings.max_gap_ms
                and iou(prior[1],shape)>=.50):
            return {"direction":direction,"target":self.target,"at_ms":stamp.captured_ms,
                    "generation":self.generation,"frames":[asdict(prior[0]),asdict(stamp)]},None
        return None,None

class RoutePolicy(TerminalV7):
    def __init__(self,target,generation,nodes,initial,snapshot,footprint,kinematics,table,envelope):
        frozen,settings,ground,parking = inputs(snapshot)
        from .parking_vision import ParkingVision
        templates = {name:Image.open(ROOT/f"assets/signs/names/ground_{name.lower()}.png").copy()
                     for name in ("HM","GS","PK")}
        parking = ParkingVision(parking.camera,parking.spec,templates,min_score=.80,min_margin=.12)
        self.half_road = snapshot.parameters.scene.road_clear_width_m/2
        self.parking_layout = Layout(0.,0.,0.,self.half_road,0.,.28)
        # The V6 class constructs a T-only reader that V9 never calls. Its
        # encoder and parking state machine are used with a rotated odom frame.
        from .plant import CONDITIONS
        super().__init__("HM",generation,self.parking_layout,frozen,settings,ground,parking,kinematics,
                         footprint_bounds=footprint.bounds,condition=CONDITIONS[0],rate_guard=False,
                         table=table,envelope=envelope,mode="v6",profiles=())
        self.target = target
        self.tracker = ParkingTrack(self.run_id,target,self.optics)
        self.nodes = {n.name:n for n in nodes}
        self.initial = initial
        self.decisions,self.crossings,self.type_checks = [],[],[]
        self.enter(nodes[0].name)

    def enter(self,name):
        self.node = self.nodes[name]
        self.node_generation = f"{self.run_id}:{name}:{len(self.crossings)}"
        self.sign = SignWindow(self.node_generation,self.target,self.settings)
        self.current_lock = self.active_gate = self.wait_ms = None
        self.state = "APPROACH"
        self.corridor_run = 0
        self.parking_hits = []
        self.precheck_hits = []
        self.precheck = None
        self.entry_pose_stamp = None

    def local_pose(self,outgoing=False):
        pose = self.pose
        node = self.node.frame
        heading = node.yaw_rad+(DIRECTIONS[self.active_gate.direction][1] if outgoing else 0.)
        x,y = rotate(pose.x+self.initial.position_m[0]-node.position_m[0],
                     pose.y+self.initial.position_m[1]-node.position_m[1],-heading)
        return Pose(x,y,angle(pose.yaw+self.initial.yaw_rad,heading))

    def crop_papers(self,query,image,pose):
        proposals,_ = self.sign_reader.detect(image,self.sign_reader.config)
        papers = []
        for p in proposals:
            if p.quad is None:
                continue
            try:
                near = self.ground.camera.ground(np.mean(p.quad,axis=0)[None,:],.001)[0]
            except ValueError:
                continue
            x = pose.x+cos(pose.yaw)*near[0]-sin(pose.yaw)*near[1]
            y = pose.y+sin(pose.yaw)*near[0]+cos(pose.yaw)*near[1]
            if abs(x-SIGN_X_M)<=.085 and abs(y)<=self.half_road:
                paper = self.sign_reader.reader.read(image,p)
                papers.append({**paper,"node_projected_xy_m":[float(x),float(y)]})
        return self.sign_reader.reader.query(papers,query),papers

    @property
    def sign_reader(self):
        return self.reader.perception

    def cross_cue(self,rgb,pose):
        # Project the two *public windows* beyond the transverse street.
        # Only current black pixels inside both windows count as observed.
        fractions = []
        for side in (-1,1):
            body = [rotate(x-pose.x,y-pose.y,-pose.yaw)
                    for x in np.linspace(.19,.34,17)
                    for y in side*np.linspace(self.half_road+.005,self.half_road+.015,5)]
            uv,z = self.ground.camera.projection(body,.0005)
            valid = self.ground.camera.inside(uv) & (z>0)
            points = np.floor(uv[valid]).astype(int)
            support = (rgb[points[:,1],points[:,0]].max(axis=1)<65).mean() if len(points)>=40 else 0.
            fractions.append(float(support))
        return fractions

    def frame(self,rgb,sim_ms,capture_ns,*,clock_ns=perf_counter_ns):
        self.rgb,self.capture_ns,self.clock_ns = rgb,capture_ns,clock_ns
        self.track_row = None
        evidence = {"consume_ms":sim_ms,"node":self.node.name,"node_generation":self.node_generation,
                    "odometry":asdict(self.pose)}
        if (self.wheel is None or self.wheel.ms!=sim_ms or self.last_frame_ms is not None and
                (sim_ms-self.last_frame_ms!=20 or capture_ns<=self.last_frame_ns)):
            return self.stop("V9_CAUSAL_ORDER"),evidence
        self.last_frame_ms,self.last_frame_ns = sim_ms,capture_ns
        stamp = CaptureStamp(self.node_generation,f"{self.node_generation}:{self.capture_sequence}",
                             self.capture_sequence,sim_ms)
        self.capture_sequence += 1
        evidence["capture"] = asdict(stamp)
        road = self.ground.observe(rgb,transverse=False)
        if not road["corridor"] and not road["corridor_conflict"]:
            bridge = interrupted_tape_pair(rgb,self.ground)
            if bridge:
                road["corridor"] = asdict(bridge)
        before = self.state
        result = self.step_route(stamp,road,evidence)
        consume_ns = clock_ns()
        if not 0<=consume_ns-capture_ns<=self.settings.max_age_ms*1_000_000:
            result = self.stop("V9_FRAME_AGE")
        evidence.update(state=self.state,prior_state=before,road=road,tracker=self.track_row,
                        consume_ns=consume_ns,first_fault=self.first_fault)
        return result,evidence

    def step_route(self,stamp,road,evidence):
        pose = self.local_pose()
        corridor = road["corridor"]
        if road["corridor_conflict"]:
            return self.stop("RGB_CORRIDOR_CONFLICT")
        if self.state=="PARKING_TRACK":
            # Canonical synthetic T coordinates, computed from the public
            # chosen lane and current wheel odometry. No bay-center prior.
            out = self.local_pose(outgoing=True)
            global_pose,self.pose = self.pose,Pose(-out.y,out.x,out.yaw+pi/2)
            self.lock = {"direction":"LEFT"}
            parked_stamp = replace(stamp,stream_id=self.run_id,capture_id=f"{self.run_id}:{stamp.sequence}")
            evidence["parking_capture"] = asdict(parked_stamp)
            try:
                return super().decide(road,None,parked_stamp)
            finally:
                self.pose = global_pose
        if self.state in ("APPROACH","OBSERVE","TO_CENTER"):
            if abs(pose.y)>.030 or abs(pose.yaw)>.15:
                return self.stop("V9_APPROACH_TUBE")
            if pose.x>=-.385 and (self.current_lock is None or pose.x<=SIGN_X_M-.105):
                query,papers = self.crop_papers(self.target,Image.fromarray(self.rgb),pose)
                evidence["recognition"] = {"query":query,"papers":papers}
                event,fault = self.sign.observe(stamp,papers,query,self.sign_reader.min_paper_coverage)
                if fault:
                    return self.stop(fault)
                if event and self.current_lock is None:
                    self.active_gate = next((g for g in self.node.gates if g.direction==event["direction"]),None)
                    if self.active_gate is None:
                        return self.stop("DIRECTION_UNAVAILABLE_AT_NODE")
                    self.current_lock = event
                    self.decisions.append({**event,"node":self.node.name,"node_kind":self.node.kind})
                    self.state = "TO_CENTER"
            goal = -.035 if self.current_lock else -.350
            remaining = goal-pose.x
            if remaining>.00016:
                return self.local_command(min(.050,remaining/.08),corridor,-pose.y,-pose.yaw,.008)
            if self.current_lock is None:
                self.state = "OBSERVE"
                if self.wait_ms is None:
                    self.wait_ms = stamp.captured_ms
                return self.stop("V9_TARGET_NOT_CONFIRMED") if stamp.captured_ms-self.wait_ms>=self.settings.observe_timeout_ms else ZERO
            if self.rest_ms<20:
                return ZERO
            bands = transverse_bands(self.rgb,self.ground)
            if self.node.kind=="t_junction":
                passed = len(bands)==1 and abs(bands[0]["body_center_m"]-(self.half_road-pose.x))<=.035
                observed_type = "t_junction"
                support = bands
            else:
                support = self.cross_cue(self.rgb,pose)
                passed = min(support)>=.60 and not bands
                observed_type = "cross"
            check = {"node":self.node.name,"observed_type":observed_type if passed else None,
                     "ms":stamp.captured_ms,"capture_id":stamp.capture_id,"support":support}
            self.type_checks.append(check)
            evidence["junction_check"] = check
            if not passed:
                return self.stop("V9_JUNCTION_GEOMETRY_UNCONFIRMED")
            self.entry_pose_stamp = stamp.captured_ms
            self.state = "EXIT" if self.active_gate.direction=="STRAIGHT" else "TURN"
        if self.state=="TURN":
            heading = DIRECTIONS[self.active_gate.direction][1]
            error = angle(heading,pose.yaw)
            if abs(pose.x+.035)>.014 or abs(pose.y)>.030:
                return self.stop("V9_PIVOT_DRIFT")
            if abs(error)>.001:
                return command(yaw=clip(error/.10,.5))
            self.state = "RECENTER"
        if self.state=="RECENTER":
            heading = DIRECTIONS[self.active_gate.direction][1]
            if abs(pose.x)>.00025:
                return command(y=clip(sin(heading)*pose.x/.10,.025),yaw=clip(2*angle(heading,pose.yaw),.15))
            self.state = "EXIT"
        if self.state in ("EXIT","PARKING_ACQUIRE"):
            out = self.local_pose(outgoing=True)
            valid = bool(corridor and abs(corridor["heading_rad"])<.15 and abs(corridor["lateral_m"])<.035)
            self.corridor_run = self.corridor_run+1 if valid else 0
            if abs(out.y)>.028 or abs(out.yaw)>.15:
                return self.stop("V9_EXIT_TUBE")
            if self.active_gate.next_node:
                rear = out.x-self.foot.half_length*abs(cos(out.yaw))-self.foot.half_width*abs(sin(out.yaw))
                handoff_limit = self.half_road+.005
                if rear>=handoff_limit and self.corridor_run>=3:
                    self.crossings.append({"node":self.node.name,"next_node":self.active_gate.next_node,
                                           "at_ms":stamp.captured_ms,"capture_id":stamp.capture_id,
                                           "odometric_rear_m":rear,"required_rear_m":handoff_limit,
                                           "direction":self.active_gate.direction})
                    self.enter(self.active_gate.next_node)
                    return self.local_command(.035,corridor,0.,0.,.008)
            elif self.precheck is None and out.x>=.025:
                parking = self.parking.inspect(Image.fromarray(self.rgb),self.target)
                evidence["upstream_bay_check"] = asdict(parking)
                if parking.reason in ("WRONG_TARGET","CONFLICTING_LABELS"):
                    return self.stop("V9_UPSTREAM_PARKING_"+parking.reason)
                if parking.usable and abs(parking.box.center_body[1])<.035 and abs(parking.box.heading_body_rad)<.13:
                    self.precheck_hits.append(stamp.capture_id)
                else:
                    self.precheck_hits.clear()
                if len(self.precheck_hits)==2:
                    self.precheck = {"at_ms":stamp.captured_ms,"captures":self.precheck_hits.copy(),
                                     "target":self.target,"odometric_center_along_m":out.x}
                # Every V9 bay has the same public setback. Reserve room for
                # wheel/pose error and braking without trusting a target map.
                no_entry = BAY_M-self.foot.box_half_length-self.foot.half_length-.025
                if self.precheck is None and out.x>=no_entry:
                    return self.stop("V9_UPSTREAM_PARKING_UNCONFIRMED")
            elif out.x>=self.half_road-.005 and valid:
                parking = self.parking.inspect(Image.fromarray(self.rgb),self.target)
                evidence["parking"] = asdict(parking)
                if parking.reason in ("WRONG_TARGET","CONFLICTING_LABELS"):
                    return self.stop("PARKING_"+parking.reason)
                if (parking.usable and abs(parking.box.center_body[1])<.035
                        and abs(parking.box.heading_body_rad)<.13):
                    self.parking_hits.append(stamp.capture_id)
                else:
                    self.parking_hits.clear()
                if len(self.parking_hits)==2:
                    self.parking_observation = {"at_ms":stamp.captured_ms,"target":self.target,
                                                "capture_ids":self.parking_hits.copy(),
                                                "upstream_name":self.precheck}
                    self.state = "PARKING_TRACK"
                    return self.step_route(stamp,road,evidence)
            if out.x>.280 and not valid:
                return self.stop("V9_EXIT_CORRIDOR_LOST")
            if self.active_gate and not self.active_gate.next_node and out.x>.278:
                return self.stop("V9_PARKING_TARGET_UNCONFIRMED")
            return self.local_command(.035,corridor if valid else None,-out.y,-out.yaw,.008)
        return ZERO


