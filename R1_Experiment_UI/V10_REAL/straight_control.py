"""Independent straight-road estimates and bounded, non-dispatching visual step proposals."""

from math import atan, hypot, isfinite

import cv2
import numpy as np

from V10_REAL.image_plane import search


ZERO = (0., 0., 0.)


def _scan_edge(gray, points):
    """Center the detected tape locally without extending the measured segment."""
    refined = []
    for x, y in points:
        col, row = round(x), round(y)
        lo, hi = max(0, col - 5), min(gray.shape[1], col + 6)
        values = gray[row, lo:hi].astype(float)
        weights = np.maximum(0, 97 - values)
        if weights.sum() >= 15:
            refined.append([float(np.dot(np.arange(lo, hi), weights) / weights.sum()), y])
    return np.asarray(refined)


def observe(rgb, mapping, fit_uv, *, refine=False):
    lane = search(rgb[:, :, ::-1])
    if not lane:
        return {'reason': 'NO_DUAL_TAPE'}
    top, bottom = (p[1] for p in lane['supported_center_segment'])
    rows = np.arange(top, bottom + 1, dtype=float)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    uv_sets = []
    for name in ('left', 'right'):
        (x0, y0), (x1, y1) = lane[name]
        uv = np.column_stack((x0 + (x1 - x0) * (rows - y0) / (y1 - y0), rows))
        uv_sets.append(_scan_edge(gray, uv) if refine else uv)
    result = {'raw_lane': lane, 'image_center_error_px': lane['center_x_px'] - 159.5}
    if any(len(points) < 7 for points in uv_sets):
        return {**result, 'reason': 'INSUFFICIENT_ROW_SUPPORT'}
    hull = cv2.convexHull(np.asarray(fit_uv, dtype=np.float32))
    interior = [cv2.pointPolygonTest(hull, tuple(float(v) for v in point), True)
                for uv in uv_sets for point in uv]
    result['inside_measured_image_hull'] = min(interior) >= 0
    result['outside_hull_max_px'] = max(0., -min(interior))
    try:
        left, right = (mapping.project(uv) for uv in uv_sets)
    except ValueError:
        return {**result, 'reason': 'GROUND_MAPPING_FAILED'}
    if any(np.ptp(points[:, 0]) < .012 or np.any(points[:, 0] <= 0) for points in (left, right)):
        return {**result, 'reason': 'INSUFFICIENT_FORWARD_SPAN'}
    a_left, b_left = np.polyfit(*left.T, 1)
    a_right, b_right = np.polyfit(*right.T, 1)
    a, b = (a_left+a_right)/2, (b_left+b_right)/2
    mid_x = float(np.median(np.concatenate((left[:, 0], right[:, 0]))))
    width = (a_left-a_right) * mid_x + b_left-b_right
    return {**result, 'reason': None, 'lateral_m': float(-b/hypot(1, a)), 'yaw_rad': -atan(a),
            'mid_width_m': float(width), 'side_heading_disagreement_rad': abs(atan(a_left)-atan(a_right)),
            'ground_span_m': min(float(np.ptp(left[:, 0])), float(np.ptp(right[:, 0])))}


def proposal(lateral, yaw, *, lateral_deadzone=.003, yaw_deadzone=.012):
    """Correct lateral and heading error in the measured body axes, with no forward drive."""
    return (0., 0. if abs(lateral) <= lateral_deadzone else max(-.012, min(.012, -.55*lateral)),
            0. if abs(yaw) <= yaw_deadzone else max(-.10, min(.10, -.75*yaw)))


def rejection(frame, road, context):
    """Fail-closed guard shared by the diagnostic and offline injected safety scenarios."""
    if context.get('operator_stop'):
        return 'OPERATOR_STOP'
    if not context.get('usb_ok'):
        return 'USB_FAULT'
    if not context.get('video_connected'):
        return 'VIDEO_DISCONNECTED'
    if not frame.get('decoded'):
        return 'DECODE_FAILED'
    received, now = frame.get('received_ns'), context.get('now_ns')
    if type(received) is not int or type(now) is not int or not 0 <= now - received <= 100_000_000:
        return 'STALE_FRAME'
    if (frame.get('stream') != context.get('stream') or type(frame.get('frame_id')) is not int or
            frame['frame_id'] <= context.get('last_frame_id', -1) or received <= context.get('stopped_ns', -1)):
        return 'FRAME_NOT_NEW'
    if context.get('hazard'):
        return 'NON_STRAIGHT_SCENE'
    if (road.get('reason') or not all(isinstance(road.get(k), (float, int)) and isfinite(road[k]) for k in ('lateral_m', 'yaw_rad'))):
        return 'ROAD_LOST'
    if (not context.get('geometry_validated') or not road.get('inside_measured_image_hull') or
            road.get('side_heading_disagreement_rad', float('inf')) > .07):
        return 'GEOMETRY_UNVALIDATED'
    if abs(road['lateral_m']) > .04 or abs(road['yaw_rad']) > .12:
        return 'OUTSIDE_CORRECTION_REGION'
    if not context.get('physical_stop_bound'):
        return 'STOP_BOUND_UNVALIDATED'
    expiry = context.get('scope_deadline_ns')
    if context.get('phase') != 'visual_straight' or type(expiry) is not int or expiry <= now:
        return 'VISUAL_AUTHORIZATION_EXPIRED'
    if (not context.get('recording') or not context.get('stationary_verified') or
            frame.get('source') != 'car_wifi'):
        return 'VISUAL_SEQUENCE_NOT_READY'
    return None


def diagnose(frame, road, context):
    reason = rejection(frame, road, context)
    fields = ('lateral_m', 'yaw_rad')
    finite = all(isinstance(road.get(key), (float, int)) and isfinite(road[key]) for key in fields)
    candidate = proposal(road['lateral_m'], road['yaw_rad']) if finite and not road.get('reason') else ZERO
    return {'candidate_si': candidate, 'eligible_si': candidate if reason is None else ZERO,
            'executable': False, 'state': reason or 'DRY_RUN_ONLY',
            'frame_id': frame.get('frame_id'), 'axis_signs': (1, -1, -1), 'action_cap_s': .25}
