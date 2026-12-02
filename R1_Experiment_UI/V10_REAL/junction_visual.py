"""T junction structure and shared outlet quality, in the oriented camera image.

No device access, metric pose or turn timer. A single frame only supplies candidates;
RoadFollower owns the observed inlet history, direction and fresh-frame confirmation.
"""
import cv2
import numpy as np


def _value(config, key, default):
    return getattr(config, key, default)


def _line_support(gray, line):
    """Measure actual black tape and both light shoulders, not Hough length alone."""
    a, b = np.asarray(line[0], float), np.asarray(line[1], float)
    distance = float(np.linalg.norm(b-a))
    if distance < 1:
        return {'support': 0., 'contrast': 0., 'length_px': distance}
    normal = np.array([-(b-a)[1], (b-a)[0]])/distance
    points = a+(b-a)*np.linspace(.05, .95, max(8, int(distance)))[:, None]
    def sample(offset):
        p = np.rint(points+normal*offset).astype(int)
        return gray[np.clip(p[:, 1], 0, gray.shape[0]-1), np.clip(p[:, 0], 0, gray.shape[1]-1)].astype(float)
    tape = np.minimum.reduce([sample(offset) for offset in (-1, 0, 1)])
    shoulder = np.minimum(sample(-6), sample(6))
    contrast = shoulder-tape
    return {'support': float(((tape < 105) & (contrast >= 8)).mean()),
            'contrast': float(np.median(contrast)), 'length_px': distance}


def _road_pair(gray, lane, arms, config):
    reasons, details = [], {}
    if not lane:
        return {'dual_boundary': False, 'continuity_ok': False, 'inlet_like': bool(arms),
                'center_x_px': None, 'width_px': None, 'reasons': ['NO_DUAL_TAPE']}
    for side in ('left', 'right'):
        details[side] = _line_support(gray, lane[side])
    top = max(lane[s][0][1] for s in ('left', 'right'))
    bottom = min(lane[s][1][1] for s in ('left', 'right'))
    rows = bottom-top+1
    if rows < _value(config, 'junction_min_pair_rows', 12):
        reasons.append('INSUFFICIENT_SHARED_ROWS')
    for side, measurements in details.items():
        if measurements['support'] < _value(config, 'junction_min_tape_support', .70):
            reasons.append(side.upper()+'_TAPE_SUPPORT_LOW')
        if measurements['contrast'] < _value(config, 'junction_min_tape_contrast', 12):
            reasons.append(side.upper()+'_TAPE_CONTRAST_LOW')
    def x_at(line, row):
        (x0, y0), (x1, y1) = line
        return x0+(x1-x0)*(row-y0)/max(1, y1-y0)
    widths = [x_at(lane['right'], y)-x_at(lane['left'], y) for y in (top, bottom)]
    if (lane.get('source') == 'short_border_pair' or rows < 2 or
            not 65 <= min(widths) <= max(widths) <= 319 or widths[-1]-widths[0] < 4):
        reasons.append('PAIR_GEOMETRY_INVALID')
    # Visible connected inlet arms must never be claimed as an outlet corridor.
    inlet_like = bool(arms)
    if inlet_like:
        reasons.append('INLET_CONNECTIONS_VISIBLE')
    dual = not any(reason != 'INLET_CONNECTIONS_VISIBLE' for reason in reasons)
    return {'dual_boundary': dual, 'continuity_ok': dual, 'inlet_like': inlet_like,
            'center_x_px': lane.get('center_x_px'), 'width_px': lane.get('width_px'),
            'shared_rows': rows, 'lines': {s: lane[s] for s in ('left', 'right')},
            'measurements': details, 'reasons': reasons}


def _motion_features(gray):
    # Ground only: exclude the background above the map and the close lower rim.
    mask = np.zeros_like(gray)
    mask[int(.39*gray.shape[0]):int(.82*gray.shape[0]), 5:-5] = 255
    orb = cv2.ORB_create(nfeatures=90, edgeThreshold=7, patchSize=15, fastThreshold=8)
    keypoints, descriptors = orb.detectAndCompute(gray, mask)
    return {'points': [[float(p.pt[0]), float(p.pt[1])] for p in keypoints],
            'descriptors': descriptors.tolist() if descriptors is not None else []}


def visual_motion(previous, current, config):
    """Conservative image-motion direction; left yaw moves the scene right.

    Matched scene motion is necessary evidence, not proof of outlet identity. The
    state machine additionally requires inlet disappearance and stable new tape.
    """
    result = {'direction_hint': None, 'dx_px': 0., 'match_count': 0, 'coherent_fraction': 0.}
    a, b = (item.get('motion_features') or {} for item in (previous or {}, current or {}))
    if not a.get('descriptors') or not b.get('descriptors'):
        return result
    ad, bd = np.asarray(a['descriptors'], np.uint8), np.asarray(b['descriptors'], np.uint8)
    if len(ad) < 2 or len(bd) < 2:
        return result
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    forward = matcher.knnMatch(ad, bd, k=2)
    reverse = {m.queryIdx: m.trainIdx for m in matcher.match(bd, ad)}
    shifts = []
    for pair in forward:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance > 48 or m.distance >= .72*n.distance or reverse.get(m.trainIdx) != m.queryIdx:
            continue
        dx, dy = np.asarray(b['points'][m.trainIdx])-a['points'][m.queryIdx]
        if abs(dy) <= 12 and abs(dx) <= 70:
            shifts.append(float(dx))
    if not shifts:
        return result
    dx = float(np.median(shifts))
    threshold = _value(config, 'junction_motion_min_dx_px', 1.5)
    coherent = float(np.mean(np.asarray(shifts)*np.sign(dx) >= threshold))
    result.update(dx_px=dx, match_count=len(shifts), coherent_fraction=coherent)
    if (len(shifts) >= _value(config, 'junction_motion_min_matches', 6) and abs(dx) >= threshold and
            coherent >= _value(config, 'junction_motion_coherence', .70)):
        result['direction_hint'] = 'LEFT' if dx > 0 else 'RIGHT'
    return result


def inlet_scene_match(anchor, current, config):
    """Reject revisiting a recorded inlet view after an apparent turn sweep.

    This is an appearance veto, not a north/south classifier. Views with too few
    distinctive ground features remain unknown rather than inventing identity.
    """
    result = {'matched': False, 'match_count': 0, 'matched_fraction': 0., 'median_shift_px': None}
    a, b = (item.get('motion_features') or {} for item in (anchor or {}, current or {}))
    if not a.get('descriptors') or not b.get('descriptors'):
        return result
    ad, bd = np.asarray(a['descriptors'], np.uint8), np.asarray(b['descriptors'], np.uint8)
    if min(len(ad), len(bd)) < 2:
        return result
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    reverse = {m.queryIdx: m.trainIdx for m in matcher.match(bd, ad)}
    shifts = []
    for pair in matcher.knnMatch(ad, bd, k=2):
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance <= 40 and m.distance < .70*n.distance and reverse.get(m.trainIdx) == m.queryIdx:
            shifts.append(np.asarray(b['points'][m.trainIdx])-a['points'][m.queryIdx])
    if not shifts:
        return result
    shifts = np.asarray(shifts)
    median = np.median(shifts, axis=0)
    coherent = np.linalg.norm(shifts-median, axis=1) <= 5
    matched = int(coherent.sum())
    fraction = matched/min(len(ad), len(bd))
    displacement = float(np.linalg.norm(median))
    result.update(match_count=matched, matched_fraction=fraction, median_shift_px=displacement)
    result['matched'] = bool(matched >= _value(config, 'junction_motion_min_matches', 6) and
                             fraction >= _value(config, 'reacquire_inlet_match_fraction', .45) and
                             displacement <= _value(config, 'reacquire_inlet_max_shift_px', 18))
    return result


def paused_scene_match(anchor, current, config):
    """Same paused scene, not an outlet identity decision.

    Require more absolute matches and less movement than the inlet-revisit veto;
    its ratio threshold need not reject a stable but JPEG-noisy paused image.
    """
    from types import SimpleNamespace
    limits = SimpleNamespace(junction_motion_min_matches=_value(config, 'pause_scene_min_matches', 12),
                             reacquire_inlet_match_fraction=_value(config, 'pause_scene_min_fraction', .30),
                             reacquire_inlet_max_shift_px=_value(config, 'pause_scene_max_shift_px', 8.))
    return inlet_scene_match(anchor, current, limits)


def crossing_observation(gray, lane, arms, config):
    """Current tape segments for a history-anchored opposite-boundary track.

    A tape has lighter ground on both sides. A background/floor step has only
    one light shoulder, so it must not replace an already observed road tape.
    Segments extend to the image's near edge so their exit can be observed.
    This does not change the existing approach-band or road-pair detectors.
    """
    height, width = gray.shape
    luma = gray.astype(np.int16)
    top = int(.36*height)
    # A nearby tape is wider than its distant projection. Sample shoulders
    # outside both the thin and thick appearance of the same tracked tape.
    margin = _value(config, 'junction_boundary_shoulder_px', 20)
    center = luma[margin:-margin]
    offsets = sorted(set((3, 5, 7, margin//2, margin)))
    above = np.maximum.reduce([luma[margin-d:height-margin-d] for d in offsets])
    below = np.maximum.reduce([luma[margin+d:height-margin+d] for d in offsets])
    contrast = np.minimum(above-center, below-center)
    minimum_contrast = _value(config, 'junction_boundary_min_contrast', 8)
    tape = ((contrast >= minimum_contrast) & (center < 160)).astype(np.uint8)*255
    mask = np.zeros_like(gray)
    mask[margin:-margin] = tape
    mask[:top] = 0
    min_span = int(width*_value(config, 'junction_boundary_min_span_fraction', .75))
    segments = cv2.HoughLinesP(mask, 1, np.pi/180, 24, minLineLength=min_span//2, maxLineGap=16)
    spread = cv2.dilate(mask, np.ones((3, 1), np.uint8))
    boundaries = []
    if segments is not None:
        for x0, y0, x1, y1 in segments.reshape(-1, 4).tolist():
            if x1 < x0:
                x0, y0, x1, y1 = x1, y1, x0, y0
            if x1-x0 < min_span//2 or abs(y1-y0) > .10*(x1-x0):
                continue
            # A short seed is allowed only if its extension is supported by
            # actual tape pixels over the full required field span.
            xs = np.arange(width)
            ys = np.rint(y0+(y1-y0)*(xs-x0)/(x1-x0)).astype(int)
            inside = (ys >= top) & (ys < height-margin)
            xs, ys = xs[inside], ys[inside]
            if len(xs) < min_span:
                continue
            supported = spread[ys, xs] > 0
            hits = np.flatnonzero(supported)
            if len(hits) < 2 or xs[hits[-1]]-xs[hits[0]] < min_span:
                continue
            first, last = hits[0], hits[-1]+1
            xs, ys, supported = xs[first:last], ys[first:last], supported[first:last]
            support = float(supported.mean())
            measured_contrast = float(np.median(contrast[np.clip(ys-margin, 0, len(contrast)-1), xs]))
            shoulder_difference = float(np.median(np.abs(luma[ys-margin, xs]-luma[ys+margin, xs])))
            if (support < .70 or measured_contrast < minimum_contrast or
                    shoulder_difference > _value(config, 'junction_boundary_max_shoulder_difference', 30)):
                continue
            # Report the tape centre, rather than whichever edge produced the
            # Hough seed; a thick near tape has many equivalent parallel seeds.
            shifts = np.arange(-margin, margin+1)
            profiles = np.array([np.median(luma[np.clip(ys+shift, 0, height-1), xs]) for shift in shifts])
            weights = np.maximum(0., min(profiles[0], profiles[-1])-profiles)
            offset = int(round(float(np.dot(shifts, weights)/weights.sum()))) if weights.sum() > 0 else 0
            centred_y = np.clip(ys+offset, 0, height-1)
            boundaries.append({'line': [[int(xs[0]), int(centred_y[0])], [int(xs[-1]), int(centred_y[-1])]],
                               'row_px': float((centred_y[0]+centred_y[-1])/2),
                               'span_px': int(xs[-1]-xs[0]), 'support': support, 'contrast': measured_contrast,
                               'shoulder_difference': shoulder_difference})
    unique = []
    for measured in sorted(boundaries, key=lambda item: item['span_px'], reverse=True):
        if all(abs(measured['row_px']-other['row_px']) > margin for other in unique):
            unique.append(measured)
    unique.sort(key=lambda item: item['row_px'])
    lower = gray[int(.54*height):height-margin]
    open_threshold = _value(config, 'junction_open_gray_threshold', 80)
    return {'boundaries': unique[:8], 'image_height_px': height,
            'open_fraction': float((lower > open_threshold).mean()),
            'left_open_fraction': float((lower[:, :int(.25*width)] > open_threshold).mean()),
            'right_open_fraction': float((lower[:, int(.75*width):] > open_threshold).mean()),
            'inlet_visible': bool(arms), 'pair_visible': bool(lane),
            'foreground_clear': not unique}


def inspect_junction(rgb, gray, lane, arms, transverse, opposite, config):
    """Reuse the measured inlet corners, opposite tape and original road detector."""
    h, w = gray.shape
    far = next((band for band in (opposite, transverse) if band and
                band.get('kind') in ('far_opposite_tape', 'transverse_tape_candidate')), None)
    far_row = far['row_px'] if far else None
    exits = {}
    for side in ('left', 'right'):
        arm = arms.get(side)
        span = abs(arm['arm'][1][0]-arm['arm'][0][0]) if arm else 0
        connected = bool(arm and span >= _value(config, 'junction_min_arm_span_px', 18))
        gap = arm['corner'][1]-far_row if arm and far else None
        open_fraction = 0.
        polygon = None
        if connected and gap is not None and gap >= _value(config, 'junction_min_boundary_gap_px', 12):
            xs = sorted(point[0] for point in arm['arm'])
            left, right = max(0, xs[0]+2), min(w, xs[1]-1)
            top, bottom = int(far_row)+5, min(p[1] for p in arm['arm'])-4
            if right > left and bottom > top:
                patch = gray[top:bottom, left:right]
                open_fraction = float((patch > _value(config, 'junction_open_gray_threshold', 80)).mean())
                polygon = [[left, top], [right, top], [right, bottom], [left, bottom]]
        dual = bool(connected and gap is not None and gap >= _value(config, 'junction_min_boundary_gap_px', 12)
                    and open_fraction >= _value(config, 'junction_min_open_fraction', .80))
        reasons = []
        if not connected:
            reasons.append('NO_CONNECTED_'+side.upper()+'_ARM')
        if far is None:
            reasons.append('NO_STRONG_OPPOSITE_BOUNDARY')
        elif gap is not None and gap < _value(config, 'junction_min_boundary_gap_px', 12):
            reasons.append('BOUNDARIES_NOT_SEPARATED')
        if connected and open_fraction < _value(config, 'junction_min_open_fraction', .80):
            reasons.append('BRANCH_OPEN_REGION_UNSUPPORTED')
        exits[side] = {'connected': connected, 'dual_boundary': dual, 'candidate': dual,
                       'outlet': 'north' if side == 'left' else 'south', 'corner': arm['corner'] if arm else None,
                       'near_boundary': arm['arm'] if arm else None,
                       'far_boundary': [[0, far_row], [w-1, far_row]] if far else None,
                       'boundary_gap_px': gap, 'open_fraction': open_fraction,
                       'open_polygon': polygon, 'reasons': reasons}
    # A local corner alone also occurs at parking frames and board seams. Only
    # opposed, aligned inlet connections establish this single-T context.
    t_context = bool(all(exits[s]['connected'] for s in exits) and
                     abs(arms['left']['corner'][1]-arms['right']['corner'][1]) <= 8 and
                     arms['right']['corner'][0]-arms['left']['corner'][0] >= .50*w)
    for outlet in exits.values():
        outlet['candidate'] = bool(outlet['dual_boundary'] and t_context)
        if not t_context:
            outlet['reasons'].append('NO_OPPOSED_T_INLET_CONNECTIONS')
    ground_top, ground_bottom = int(.39*h), int(.82*h)
    near_row = ground_top+_value(config, 'junction_corner_near_fraction', .70)*(ground_bottom-ground_top)
    near_corners = (all(exits[s]['candidate'] for s in exits) and
                    min(arms[s]['corner'][1] for s in exits) >= near_row)
    # When both inner corners have passed out of the field of view, require a
    # current far tape plus open near-field space on BOTH sides. History is
    # deliberately not inferred from this single frame.
    side_open = [float((gray[ground_top+35:ground_bottom, x0:x1] > _value(config, 'junction_open_gray_threshold', 80)).mean())
                 for x0, x1 in ((0, int(.20*w)), (int(.80*w), w))]
    pair = _road_pair(gray, lane, arms, config)
    open_crossroad = bool(far and not arms and not pair['dual_boundary'] and
                          min(side_open) >= _value(config, 'junction_min_open_fraction', .80))
    # USB #767 and USB17 independently disprove "corners gone => arrived".
    # Retain that appearance for review; it is not an actionable position.
    kind = 'connected_corners_near' if near_corners else None
    reasons = [] if kind else ['CURRENT_INTERSECTION_GEOMETRY_INSUFFICIENT']
    if open_crossroad:
        reasons.append('OPEN_VIEW_CANNOT_LOCATE_VEHICLE')
    crossing = crossing_observation(gray, lane, arms, config)
    return {'version': 'R1-T-visual-2',
            'position': {'candidate': bool(kind), 'kind': kind, 'mode': kind,
                         'near_corners': bool(near_corners), 'open_view_unlocalized': open_crossroad,
                         'requires_inlet_history': True,
                         'near_corner_reference_row_px': near_row, 'side_open_fractions': side_open,
                         'reasons': reasons},
            'exits': exits, 'reacquire': pair,
            'crossing': crossing,
            'motion_features': _motion_features(gray),
            'opposite_boundary': [[0, far_row], [w-1, far_row]] if far else None,
            'limitations': ['STATIC_SYMMETRIC_PAIR_DOES_NOT_IDENTIFY_NORTH_OR_SOUTH',
                            'POSITION_CANDIDATE_REQUIRES_FIELD_CONFIRMATION']}


def draw_junction(draw, evidence):
    for boundary in (evidence.get('crossing') or {}).get('boundaries', ()):
        draw.line([tuple(point) for point in boundary['line']], fill='#78baff', width=2)
    for side, outlet in evidence['exits'].items():
        color = '#76ff89' if outlet['candidate'] else '#ffc757'
        for name in ('near_boundary', 'far_boundary'):
            if outlet[name]:
                draw.line([tuple(point) for point in outlet[name]], fill=color, width=2)
        if outlet['corner']:
            x, y = outlet['corner']
            draw.ellipse((x-4, y-4, x+4, y+4), outline=color, width=2)
        if outlet['open_polygon']:
            draw.polygon([tuple(point) for point in outlet['open_polygon']], outline=color)
        draw.text((4 if side == 'left' else 191, 8),
                  f'{side.upper()} exit={int(outlet["candidate"])}', fill=color, stroke_width=1, stroke_fill='black')
    position, pair = evidence['position'], evidence['reacquire']
    draw.text((4, 23), f'POSITION candidate={int(position["candidate"])}', fill='white', stroke_width=1, stroke_fill='black')
    draw.text((4, 38), f'PAIR={int(pair["dual_boundary"])} inlet={int(pair["inlet_like"])}',
              fill='#76f8ff', stroke_width=1, stroke_fill='black')
    draw.text((4, 220), (position['kind'] or position['reasons'][0])[:44],
              fill='white', stroke_width=1, stroke_fill='black')
