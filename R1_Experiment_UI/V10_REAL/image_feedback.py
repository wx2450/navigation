"""Fixed-row image feedback for straight-road experiments, with no transport side effects."""

from math import hypot

import cv2
import numpy as np

from V10_REAL.image_plane import search_gray


ROWS = (120, 124, 128)
MAX_AGE_NS = 100_000_000
AXIS_SIGNS = (1, -1, -1)


def validate_model(model):
    matrix = np.asarray(model['response'], dtype=float)
    reference = model['reference']
    if (tuple(row['row'] for row in reference) != ROWS or matrix.shape != (len(ROWS),2) or
            not np.isfinite(matrix).all() or not np.isfinite(model['deadband']) or model['deadband'] < 0 or
            any(not np.isfinite(row['center']) or not np.isfinite(row['width']) or row['width'] <= 0
                for row in reference)):
        raise ValueError('图像反馈模型的行位置、宽度或响应矩阵无效')
    return model


def _edge(gray, line, row):
    (x0, y0), (x1, y1) = line
    if not y0 <= row <= y1 or y0 == y1:
        return None
    x = round(x0 + (x1-x0)*(row-y0)/(y1-y0))
    if not 5 <= x < gray.shape[1]-5:
        return None
    samples = gray[row, x-5:x+6].astype(float)
    weights = np.maximum(0, 97-samples)
    if weights.max() < 12 or weights.sum() < 20:
        return None
    return float(np.dot(np.arange(x-5, x+6), weights)/weights.sum())


def features(gray, lane):
    if not lane:
        return {'reason': 'NO_DUAL_TAPE'}
    samples = []
    for row in ROWS:
        left, right = (_edge(gray, lane[side], row) for side in ('left','right'))
        if left is None or right is None or right-left < 65:
            return {'reason': 'ROWS_UNSUPPORTED', 'samples': samples}
        samples.append({'row': row, 'left':left, 'right':right, 'center':(left+right)/2, 'width':right-left})
    slopes = {key: (samples[-1][key]-samples[0][key])/(ROWS[-1]-ROWS[0])
              for key in ('left','right','center','width')}
    if slopes['left'] >= 0 or slopes['right'] <= 0 or slopes['width'] < .5:
        return {'reason':'INCONSISTENT_TAPE', 'samples':samples, 'slopes':slopes}
    lengths = {side:hypot(lane[side][1][0]-lane[side][0][0], lane[side][1][1]-lane[side][0][1])
               for side in ('left', 'right')}
    return {'reason':None, 'samples':samples, 'slopes':slopes, 'edge_length_px':lengths,
            'shared_rows':lane['shared_rows'], 'confidence': min(1., (lane['shared_rows']-1)/15)}


def extract(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return features(gray, search_gray(gray))


def error(observation, reference):
    return np.array([(sample['center']-wanted['center'])/wanted['width']
                     for sample,wanted in zip(observation['samples'],reference,strict=True)])


def staged_values(vector):
    return np.array([vector[-1], vector[-1]-vector[0]])


def corrections(vector, response, deadband):
    vector, matrix = np.asarray(vector), np.asarray(response)
    a = staged_values(vector)
    diag = np.diag(np.column_stack([staged_values(matrix[:, j]) for j in range(2)]))
    step = np.divide(-a, diag, out=np.zeros(2), where=np.abs(diag)>1e-6)
    dominant = int(np.argmax(np.abs(step)))
    staged = np.zeros(2)
    staged[dominant] = step[dominant]
    ridge = .08*np.linalg.norm(matrix, ord=2)**2
    joint = (np.linalg.solve(matrix.T@matrix+ridge*np.eye(2), -matrix.T@vector)
             if ridge > 0 else np.zeros(2))
    if np.linalg.norm(vector) <= deadband:
        return {'A_staged': [0.,0.], 'B_joint': [0.,0.]}
    return {'A_staged': np.clip(staged,-1,1).tolist(), 'B_joint': np.clip(joint,-1,1).tolist()}


def non_straight(vision):
    return bool((vision.get('pixel_transverse') or {}).get('row_px') is not None or
                (vision.get('junction') or {}).get('row_px') is not None or
                vision.get('pixel_parking') or (vision.get('parking') or {}).get('box'))


def diagnose(frame, vision, model, now_ns):
    """Pure diagnostic. Keep current evidence, freshness and dispatch decisions distinct."""
    observation = vision.get('ibvs_features') or {}
    reason = None
    age_ns = now_ns-frame['received_ns']
    if not 0 <= age_ns <= MAX_AGE_NS:
        reason = 'STALE_FRAME'
    elif vision.get('error'):
        reason = 'DECODE_FAILED'
    elif non_straight(vision):
        reason = 'NON_STRAIGHT_SCENE'
    elif observation.get('reason') or not observation.get('samples'):
        reason = observation.get('reason') or 'FEATURES_MISSING'
    else:
        ratios = [row['width']/ref['width'] for row,ref in zip(observation['samples'],model['reference'],strict=True)]
        if not all(.65 <= ratio <= 1.40 for ratio in ratios):
            reason = 'OUTSIDE_REFERENCE_APERTURE'
    offsets = error(observation, model['reference']) if reason is None else None
    return {'state': reason or 'DRY_RUN', 'age_host_ms': age_ns/1e6, 'frame_id':frame['frame_id'],
            'stream': frame['stream'], 'source': frame.get('source'), 'clock': 'host_monotonic_receive',
            'evaluated_ns':now_ns,
            'axis_signs': AXIS_SIGNS, 'frame_valid_until_ns':frame['received_ns']+MAX_AGE_NS,
            'error':offsets.tolist() if offsets is not None else None,
            'normalized_candidates':corrections(offsets,model['response'],model['deadband']) if offsets is not None else {},
            'request_si': (0.,0.,0.), 'executable':False}
