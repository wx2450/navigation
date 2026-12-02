"""Named box tracking and bounded encoder continuation for DEVELOPMENT."""

from collections import deque

from dataclasses import asdict, dataclass

from math import cos, hypot, sin

from time import perf_counter_ns

from types import SimpleNamespace

import numpy as np

from .navigator import Pose, angle

from .fusion import in_box, rotate

FRAME_MS = 100

TERMINAL_M = .038

TERMINAL_MS = 2000

HOLD_MS = 500

SPEED = .025

CONFLICTS = {"WRONG_TARGET", "CONFLICTING_LABELS", "UNASSIGNED_NAMED_PAPER"}

AXES = ("longitudinal", "lateral", "yaw")

def box_at_local(odometry, relative):
    x, y = rotate(relative.x, relative.y, odometry.yaw)
    return Pose(odometry.x+x, odometry.y+y, odometry.yaw+relative.yaw)

def box_at_robot(local_box, odometry):
    x, y = rotate(local_box.x-odometry.x, local_box.y-odometry.y, -odometry.yaw)
    return Pose(x, y, angle(local_box.yaw, odometry.yaw))

def correction(box, camera, spec):
    """Perspective correction from the earlier Scope A audit, applied to F chroma fits."""
    nx, ny = cos(box.heading_body_rad), sin(box.heading_body_rad)
    half_tape = spec.tape_m/2
    x = box.center_body[0] + (spec.length_m/2+half_tape)*nx
    depth = cos(camera.pitch)*(x-camera.origin[0])+sin(camera.pitch)*(camera.origin[2]-spec.tape_z_m)
    if depth <= 0:
        raise ValueError("PARKING_NONPOSITIVE_TAPE_DEPTH")
    gradient = cos(camera.pitch)*nx
    offset = 2*half_tape**2*gradient/(depth+hypot(depth, 2*half_tape*gradient))
    return Pose(box.center_body[0]+offset*nx, box.center_body[1]+offset*ny, box.heading_body_rad)

@dataclass(frozen=True)
class Source:
    capture_id: str
    sequence: int
    sim_ms: int
    wall_ns: int
    path_m: float

    def ages(self, current, now_ns):
        return {"sim_ms": current.sim_ms-self.sim_ms,
                "wall_ms": (now_ns-self.wall_ns)/1e6, "path_m": current.path_m-self.path_m}

@dataclass(frozen=True)
class Fix:
    pose: Pose | None
    source: str
    reason: str | None
    support: dict
    red_context: str | None = None

class Optics:
    def __init__(self, reader):
        # v5 has already loaded its checked detect/recognize modules.
        from .vision import refine_a, red_mask, subpixel, visible_context
        from .shadow_stream import support_rows
        from .terminal import center_points, measure_band, unproject_line

        self.reader = reader
        self.camera, self.spec = reader.camera, reader.spec
        self.refine, self.refine_a = subpixel.refine, refine_a
        self.red_mask, self.context = red_mask, visible_context
        self.support_rows, self.measure_band = support_rows, measure_band
        self.center_points, self.unproject_line = center_points, unproject_line

    def near_edge(self, rgb, relative):
        """Seek independent pixel support for the near inner edge if it projects onscreen."""
        forward = np.array([cos(relative.yaw), sin(relative.yaw)])
        lateral = np.array([-forward[1], forward[0]])
        center = np.array([relative.x, relative.y])
        near = center-self.spec.length_m/2*forward
        ends = near+np.array([1., -1.])[:, None]*self.spec.width_m/2*lateral
        inner, depth = self.camera.projection(ends, self.spec.tape_z_m)
        outer, outside_depth = self.camera.projection(ends-self.spec.tape_m*forward, self.spec.tape_z_m)
        if (np.any(depth <= 0) or np.any(outside_depth <= 0)
                or not self.camera.inside(inner).all() or not self.camera.inside(outer).all()):
            return {"source": "PUBLIC_LENGTH", "reason": "NEAR_EDGE_OUT_OF_VIEW"}
        lo, hi = sorted(inner[:, 0])
        columns = np.arange(int(lo+.2*(hi-lo))+1, int(hi-.2*(hi-lo)))
        if len(columns) < 12:
            return {"source": "PUBLIC_LENGTH", "reason": "NEAR_EDGE_INSUFFICIENT_COLUMNS"}
        start = np.floor(np.polyval(np.polyfit(*inner.T, 1), columns+.5)-1.5).astype(int)
        end = np.ceil(np.polyval(np.polyfit(*outer.T, 1), columns+.5)+1.5).astype(int)
        mask = self.red_mask(rgb)
        support = []
        for u, low, high in zip(columns, start, end, strict=True):
            if 0 < low < high < mask.shape[0]:
                red = np.flatnonzero(mask[low:high, u])
                if len(red) and 0 < red[0] and red[-1] < high-low-1 and len(red) == red[-1]-red[0]+1:
                    support.append((u+.5, float(low+red[0])))
        if len(support) >= max(12, len(columns)*.75):
            u, v = np.array(support).T
            fit = np.polyfit(u, v, 1)
            rms = float(np.sqrt(np.mean((np.polyval(fit, u)-v)**2)))
            if rms <= 1.5:
                return {"source": "RGB_NEAR_INNER_EDGE", "columns": len(u),
                        "fit_v_from_u": fit.tolist(), "rms_px": rms}
        return {"source": "PUBLIC_LENGTH", "reason": "NEAR_EDGE_UNCONFIRMED", "columns": len(support)}

    def measure(self, rgb, observed):
        if observed.box is None:
            return Fix(None, "NONE", observed.reason, {"seed_side_rows": len(self.support_rows(rgb))})
        result = self.refine(rgb, observed.box, self.camera, self.spec)
        if result.reason == "SUBPIXEL_CROSSBAR_SUPPORT_INSUFFICIENT":
            result = self.refine_a(rgb, observed.box, self.camera, self.spec)
        if result.box is None:
            return Fix(None, "NONE", result.reason, {"seed_side_rows": len(self.support_rows(rgb))})
        context = self.context(self.red_mask(rgb), result.box, self.camera, self.spec)
        pose = correction(result.box, self.camera, self.spec)
        return Fix(pose, "F_CHROMA_PERSPECTIVE", None, {
            **result.evidence, "far_inner_corners_uv": result.box.corners_uv,
            "side_segments_uv": result.box.sides_uv,
            "near_edge": self.near_edge(rgb, pose),
        }, context)

    def cropped_outer_edge(self, rgb, predicted):
        """Fit the still-observed outer edge after the inner edge crosses the bottom."""
        c, s = cos(predicted.yaw), sin(predicted.yaw)
        u = np.arange(128, 192)+.5
        tape_z = self.spec.tape_z_m
        inner_rho = c*predicted.x+s*predicted.y+self.spec.length_m/2
        # The central rays at the bottom must meet (or just touch) the predicted
        # stripe. Both an unpredicted crop and a fully invisible band are rejected.
        bottom = self.camera.ground(np.column_stack((u, np.full(len(u), rgb.shape[0]))), tape_z)
        bottom_rho = bottom@np.array([c, s])
        if np.any(bottom_rho < inner_rho-.003) or np.any(bottom_rho > inner_rho+self.spec.tape_m+.003):
            return None, "FAR_BAND_CROP_NOT_PREDICTED"
        r, g, b = rgb[:, 128:192].astype(np.int16).transpose(2, 0, 1)
        chroma = r-2*g+b
        mask = chroma >= 24
        starts = mask & ~np.vstack((np.zeros_like(mask[:1]), mask[:-1]))
        if not np.all(mask[-1] & (starts.sum(axis=0) == 1)):
            return None, "FAR_BAND_CROP_NO_CONTINUOUS_OUTER_EDGE"
        first = np.argmax(mask, axis=0)
        if np.any(first <= 1) or np.any(first >= rgb.shape[0]-2):
            return None, "FAR_BAND_CROP_OUTER_EDGE_UNBRACKETED"
        endpoints, residual = self.center_points(u, first.astype(float))
        rho, heading = self.unproject_line(self.camera, tape_z, endpoints)
        evidence = {"mode": "BOTTOM_CROPPED_OUTER_EDGE", "fit_residual_px": residual,
                    "row_limits": [int(first.min()), int(first.max())],
                    "rho_residual_m": float(rho-inner_rho-self.spec.tape_m),
                    "normal_residual_rad": angle(heading, predicted.yaw)}
        if residual > 1.5 or abs(evidence["rho_residual_m"]) > .006 or abs(evidence["normal_residual_rad"]) > .09:
            return evidence, "FAR_BAND_CROP_OUTER_EDGE_CONFLICT"
        return evidence, None

    def partial(self, rgb, predicted, *, terminal=False):
        """A raw line is a veto check. It never refreshes axes or name evidence."""
        expected_box = SimpleNamespace(center_body=(predicted.x, predicted.y), heading_body_rad=predicted.yaw)
        issue = self.context(self.red_mask(rgb), expected_box, self.camera, self.spec)
        if issue:
            return None, issue
        try:
            line, why = self.measure_band(rgb, self.camera, self.spec.tape_z_m, self.spec.tape_m)
        except ValueError:
            return None, "NO_VALID_PARTIAL_PROJECTION"
        if not line:
            if terminal and why == "BAND_TOUCHES_IMAGE_EDGE":
                return self.cropped_outer_edge(rgb, predicted)
            return None, why
        expected_rho = (cos(predicted.yaw)*predicted.x+sin(predicted.yaw)*predicted.y
                        +(self.spec.length_m+self.spec.tape_m)/2)
        evidence = {**asdict(line), "rho_residual_m": line.rho_m-expected_rho,
                    "normal_residual_rad": angle(line.normal_rad, predicted.yaw)}
        if abs(evidence["rho_residual_m"]) > .006 or abs(evidence["normal_residual_rad"]) > .09:
            return evidence, "RAW_FAR_BAND_CONFLICT"
        return evidence, None

class ParkingTrack:
    """All positions live in the run's encoder-local frame, with a finite name lease."""

    def __init__(self, generation, target, optics):
        self.generation, self.target, self.optics = generation, target, optics
        self.name = self.anchor = self.pending = self.previous = self.local_box = None
        self.proof = ()
        self.fixes = deque(maxlen=7)
        self.fault = None
        self.terminal = False

    def reject(self, why, evidence):
        self.fault = self.fault or why
        return None, {**evidence, "status": "UNKNOWN", "reason": self.fault}

    def accept_fix(self, candidate, source):
        self.fixes.append((candidate, source))
        values = np.array([(p.x, p.y, angle(p.yaw, candidate.yaw)) for p, _ in self.fixes])
        x, y, yaw = np.median(values, axis=0)
        self.local_box = Pose(float(x), float(y), float(yaw+candidate.yaw))
        self.anchor = source

    def update(self, generation, stamp, capture_ns, rgb, observed, odometry, path_m, *, clock=perf_counter_ns):
        now = Source(stamp.capture_id, stamp.sequence, stamp.captured_ms, capture_ns, path_m)
        evidence = {"named_proof": self.proof}
        if self.fault:
            return self.reject(self.fault, evidence)
        if generation != self.generation or stamp.stream_id != self.generation:
            return self.reject("PARKING_GENERATION_REVOKED", evidence)
        if (stamp.capture_id != f"{generation}:{stamp.sequence}" or now.sequence < 0 or now.sim_ms < 0
                or self.previous and (now.sequence != self.previous.sequence+1
                                      or now.sim_ms != self.previous.sim_ms+20
                                      or now.wall_ns <= self.previous.wall_ns
                                      or now.path_m < self.previous.path_m)):
            return self.reject("PARKING_CAPTURE_ORDER", evidence)
        if not 0 <= clock()-capture_ns <= FRAME_MS*1_000_000:
            return self.reject("PARKING_FRAME_STALE", evidence)
        self.previous = now
        if observed.reason in CONFLICTS or observed.observed not in (None, self.target):
            return self.reject("PARKING_LABEL_CONFLICT", {**evidence, "label_reason": observed.reason})
        fix = self.optics.measure(rgb, observed)
        evidence["fix"] = asdict(fix)
        if fix.red_context:
            return self.reject(fix.red_context, evidence)
        named = observed.usable and observed.observed == self.target and fix.pose is not None
        candidate = box_at_local(odometry, fix.pose) if fix.pose else None
        if self.local_box and candidate:
            predicted = box_at_robot(self.local_box, odometry)
            residual = (fix.pose.x-predicted.x, fix.pose.y-predicted.y, angle(fix.pose.yaw, predicted.yaw))
            evidence["full_fix_innovation"] = residual
            if abs(residual[0]) > .010 or abs(residual[1]) > .006 or abs(residual[2]) > .065:
                return self.reject("PARKING_FULL_BOX_INNOVATION", evidence)
        consumed = clock()
        if not 0 <= consumed-capture_ns <= FRAME_MS*1_000_000:
            return self.reject("PARKING_FRAME_STALE", evidence)
        # At most half a bay length after the last locally named full box.
        name_path = self.optics.spec.length_m/2
        name_horizon = round(1000*name_path/SPEED)+HOLD_MS
        if self.name:
            name_age = self.name.ages(now, consumed)
            if (not 0 <= name_age["wall_ms"] <= name_horizon or name_age["sim_ms"] > name_horizon
                    or name_age["path_m"] > name_path):
                return self.reject("PARKING_NAME_EVIDENCE_EXPIRED", {**evidence, "name_age": name_age})
        else:
            if not named:
                self.pending = None
                return None, {**evidence, "status": "WAITING_NAMED_PAIR", "reason": fix.reason or observed.reason}
            prior, self.pending = self.pending, (candidate, now)
            if prior is None:
                return None, {**evidence, "status": "WAITING_NAMED_PAIR", "reason": "FIRST_NAMED_FULL"}
            other, packet = prior
            if (hypot(candidate.x-other.x, candidate.y-other.y) > .010
                    or abs(angle(candidate.yaw, other.yaw)) > .065):
                return self.reject("PARKING_NAMED_PAIR_INCONSISTENT", evidence)
            self.proof = (packet.capture_id, now.capture_id)
            self.accept_fix(other, packet)
            self.name = now
        # Only a new name with a compatible full box extends the semantic lease.
        if named:
            self.name = now
        name_age = self.name.ages(now, consumed)
        if candidate:
            self.accept_fix(candidate, now)
            self.terminal = False
        predicted = box_at_robot(self.local_box, odometry)
        car = in_box(predicted)
        age = self.anchor.ages(now, consumed)
        mode = "FUSED_FULL"
        if not candidate:
            line, issue = self.optics.partial(rgb, predicted, terminal=self.terminal)
            evidence["unassigned_band"] = line
            if issue:
                return self.reject(issue, evidence)
            consumed = clock()
            age = self.anchor.ages(now, consumed)
            if not 0 <= consumed-capture_ns <= FRAME_MS*1_000_000:
                return self.reject("PARKING_FRAME_STALE", evidence)
            name_age = self.name.ages(now, consumed)
            if name_age["wall_ms"] > name_horizon:
                return self.reject("PARKING_NAME_EVIDENCE_EXPIRED", {**evidence, "name_age": name_age})
            remaining = -car.x
            terminal_ok = (0 <= remaining <= TERMINAL_M and abs(car.y) <= .004 and abs(car.yaw) <= .015
                           and max(age["sim_ms"], age["wall_ms"])+1000*remaining/SPEED+HOLD_MS+20 <= TERMINAL_MS
                           and age["path_m"]+hypot(remaining, car.y) <= TERMINAL_M)
            self.terminal = self.terminal or terminal_ok
            if self.terminal:
                if (age["sim_ms"] > TERMINAL_MS-HOLD_MS or age["wall_ms"] > TERMINAL_MS-HOLD_MS
                        or age["path_m"] > TERMINAL_M or abs(car.y) > .004 or abs(car.yaw) > .015):
                    return self.reject("TERMINAL_ODOMETRY_LEASE_EXPIRED", evidence)
                mode = "TERMINAL_ODOM_ONLY"
            elif max(age["sim_ms"], age["wall_ms"]) <= FRAME_MS and age["path_m"] <= SPEED*FRAME_MS/1000:
                mode = "BRIEF_GEOMETRY_MISS"
            else:
                return self.reject("PARKING_GEOMETRY_LEASE_EXPIRED", evidence)
        return car, {**evidence, "status": mode, "reason": None, "named_proof": self.proof,
                     "name_anchor": asdict(self.name), "name_age": name_age,
                     "pose_source": asdict(self.anchor), "pose_age": age, "pose_in_box": asdict(car),
                     "axes": {axis: {"capture_id": self.anchor.capture_id,
                                     "refreshed_this_frame": bool(candidate)} for axis in AXES},
                     "uncertainty_bound": "UNKNOWN"}


