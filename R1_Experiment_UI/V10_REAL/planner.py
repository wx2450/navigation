"""Diagnostic real-car approach planning on fresh camera data and actual calibration."""
from math import isfinite

ZERO = (0.0, 0.0, 0.0)


def plan(vision, age_ms, *, stale_ms=100):
    target = vision.get('target')
    road = vision.get('v10_real')
    if not 0 <= age_ms <= stale_ms:
        state, body = 'STALE_FRAME', ZERO
    elif not vision.get('calibration_sha256'):
        state, body = 'WAIT_CALIBRATION', ZERO
    elif vision.get('road_failure') or not road:
        state, body = 'WAIT_ROAD', ZERO
    elif vision.get('parking', {}).get('box'):
        state, body = 'PARKING_CANDIDATE_HOLD', ZERO
    elif (vision.get('junction') or {}).get('row_px') is not None:
        state, body = 'JUNCTION_HOLD', ZERO
    else:
        lateral, yaw = road['diagnostic_vehicle_lateral_m'], road['diagnostic_vehicle_yaw_rad']
        if not (isfinite(lateral) and isfinite(yaw) and abs(lateral) <= .025 and abs(yaw) <= .14):
            state, body = 'OUTSIDE_APPROACH_TUBE', ZERO
        else:
            state = 'APPROACH_DRY_RUN'
            body = (.015, max(-.012, min(.012, -0.7*lateral)), max(-.12, min(.12, -0.9*yaw)))
    return {'target': target, 'state': state, 'planned_si': body, 'executable': False,
            'reason': 'V10_REAL_DRY_RUN_ONLY', 'host_frame_age_ms': age_ms}
