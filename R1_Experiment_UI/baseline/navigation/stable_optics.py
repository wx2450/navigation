"""Rectangular side-supported alternative for a discontinuous far-band angle."""

from dataclasses import replace

from math import atan2

import numpy as np

from .navigator import angle

from .parking_track import Fix, Optics, correction

class StableOptics(Optics):
    def measure(self, rgb, observed):
        original = super().measure(rgb, observed)
        if not original.pose or original.red_context not in (None, "UNEXPLAINED_RED_CONTEXT"):
            return original
        supported = self.side_supported(rgb, observed, original)
        return supported or original

    def side_supported(self, rgb, observed, original):
        spec, camera = self.spec, self.camera
        report = original.support
        if min(report["side_rows"]) < 24 or report["crossbar_columns"] < 32:
            return None
        segments = np.array([camera.ground(line, spec.tape_z_m) for line in report["side_segments_uv"]])
        side = segments[:,0]-segments[:,1]
        lengths = np.linalg.norm(side, axis=1)
        if min(lengths) < .055:
            return None
        side /= lengths[:,None]
        theta = [atan2(y,x) for x,y in side]
        if abs(angle(*theta)) > .006:
            return None
        forward = side.mean(axis=0)
        forward /= np.linalg.norm(forward)
        heading = atan2(forward[1], forward[0])
        disagreement = abs(angle(heading, original.pose.yaw))
        if not .008 <= disagreement <= .035:
            return None
        mask = self.red_mask(rgb)
        if self.context(mask, observed.box, camera, spec):
            return None
        # Rotate the optical far-edge estimate around its midpoint, retaining
        # observed distance. Intersect with each independently fitted side.
        uv = np.array(report["far_inner_corners_uv"])
        mid = camera.ground(uv, spec.tape_z_m).mean(axis=0)
        start = segments[:,1]
        far = start + (((mid-start)@forward)/ (side@forward))[:,None]*side
        pixels, depth = camera.projection(far, spec.tape_z_m)
        # Compare image-space lines at the SAME column to conserve optical support.
        slope, offset = np.polyfit(*uv.T,1)
        residual = float(np.max(np.abs(pixels[:,1]-(slope*pixels[:,0]+offset))))
        width = float(np.linalg.norm(far[0]-far[1]))
        if (residual > 1.5 or np.any(depth <= 0) or not camera.inside(pixels).all()
                or abs(width-spec.width_m)>2*spec.tape_m):
            return None
        center = far.mean(axis=0)-spec.length_m/2*forward
        box = replace(observed.box, corners_uv=tuple(map(tuple,pixels)), center_body=tuple(center),
                      heading_body_rad=heading, measured_width_m=width)
        basis = np.column_stack((forward, [-forward[1],forward[0]]))
        for label in observed.labels:
            if label.name:
                paper = camera.ground(label.corners_uv, spec.paper_z_m)
                if np.any(np.abs((paper-center)@basis)>[spec.length_m/2,spec.width_m/2]):
                    return None
        context = self.context(mask, box, camera, spec)
        if context:
            return None
        return Fix(correction(box,camera,spec), "SIDE_CONSTRAINED_FAR_EDGE", None, {
            **report, "far_inner_corners_uv": box.corners_uv,
            "near_edge": self.near_edge(rgb, correction(box,camera,spec)),
            "original_far_axis_disagreement_rad": disagreement,
            "side_angle_disagreement_rad": abs(angle(*theta)), "max_far_line_residual_px": residual,
            "original_pose_rad_m": [original.pose.x, original.pose.y, original.pose.yaw],
            "original_red_context": original.red_context,
        }, None)


