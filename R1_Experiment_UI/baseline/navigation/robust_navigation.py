"""Road-relative registration for the perturbed A20 DEVELOPMENT runs."""

from dataclasses import asdict

from math import atan, cos

from statistics import median

import numpy as np

from .navigator import Pose, ZERO, interrupted_tape_pair

from .parking_navigator import ParkingNavigator

from .sensors import runs

STATIONARY_REGISTRATION_FRAMES = 3

REGISTRATION_DEADLINE_MS = 100

LANE_POSITION_DEADBAND_M = .001

LANE_YAW_DEADBAND_RAD = .004

def road_relative_pose(corridor):
    """Invert the observed road centerline in body coordinates."""
    yaw = -corridor["heading_rad"]
    return -corridor["lateral_m"]*cos(yaw), yaw

def fit_registration_tapes(rgb, ground, x_limit_m):
    """Use the two individually clipped black tapes with a common longitudinal axis."""
    amber, dark = ground.masks(rgb), rgb.max(axis=2) < 60
    side_rows = {-1: {}, 1: {}}
    for row in ground.lane_rows:
        for lo, hi in runs(dark[row]):
            if not (3 <= lo < hi <= 317 and hi-lo <= 30
                    and amber[row, lo-3:lo].any() and amber[row, hi:hi+3].any()):
                continue
            (x, y), = ground.camera.ground([((lo+hi)/2, row+.5)], 0.)
            if .19 <= x <= x_limit_m and .10 <= abs(y) <= .20:
                side = side_rows[1 if y > 0. else -1]
                if row in side:
                    return None
                side[row] = (x, y)
    points, slopes = [], []
    for side in side_rows.values():
        ordered = np.array(sorted(side), dtype=int)
        segments = np.split(ordered, np.flatnonzero(np.diff(ordered) != 1)+1)
        chosen = max(segments, key=len)
        if len(chosen) < 14:
            return None
        values = np.array([side[v] for v in chosen])
        if np.ptp(values[:, 0]) < .050:
            return None
        points.append(values)
        slopes.append(float(np.polyfit(*values.T, 1)[0]))
    if max(np.ptp(p[:, 0]) for p in points) < .075 or abs(slopes[0]-slopes[1]) > .020:
        return None
    centered = np.concatenate([p-p.mean(axis=0) for p in points])
    x, y = centered.T
    slope = (x @ y)/(x @ x)
    intercepts = [(p[:, 1]-slope*p[:, 0]).mean() for p in points]
    residual = np.concatenate([p[:, 1]-slope*p[:, 0]-b for p,b in zip(points, intercepts, strict=True)])
    rms = float(np.linalg.norm(residual)/np.sqrt(len(residual)))
    heading = atan(slope)
    width = float((intercepts[1]-intercepts[0])*cos(heading))
    if not .27 <= width <= .33 or rms > .003:
        return None
    return {"source": "BLACK_TAPE_INDIVIDUAL_SPANS", "lateral_m": float(np.mean(intercepts)),
            "heading_rad": heading, "width_m": width, "support_per_side": [len(a) for a in points],
            "spans_m": [float(np.ptp(a[:, 0])) for a in points], "rms_m": rms}


