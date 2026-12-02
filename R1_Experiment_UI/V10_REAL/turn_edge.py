"""TURN heading feedback from measured tape, never an invented single-line centre.

Reader shares its existing Hough measurements. The caller owns T/exit identity,
turn direction, entry disappearance and a confirmed horizon from earlier pairs.
"""
from math import acos, cos, isfinite, radians

import cv2
import numpy as np

from V10_REAL.junction_visual import _line_support

GROUND_TOP, GROUND_BOTTOM = .39, .98
MIN_TAPE_LENGTH_PX, MIN_TAPE_THICKNESS_PX = 21, 4
ROLE_MIN_NORMAL_X = .35
ASSOCIATION_MAX_ANGLE_RAD = radians(20)
AMBIGUITY_SCORE_MARGIN = .12
OFFSET_GAIN_RATIO = .35
ALIGNMENT_YAW_FRACTION = .25


def _line(value):
    try:
        points = np.asarray(value, dtype=float).reshape(2, 2)
    except (ValueError, TypeError):
        return None
    if not np.isfinite(points).all():
        return None
    if abs(points[1,1]-points[0,1]) <= 1e-4*np.linalg.norm(points[1]-points[0]):
        points = points.copy()
        points[:,1] = points[:,1].mean()  # Remove fitLine float noise at exactly horizontal tape.
    if points[0, 1] > points[1, 1] or points[0, 1] == points[1, 1] and points[0, 0] > points[1, 0]:
        points = points[::-1]
    return points if np.linalg.norm(points[1]-points[0]) >= 1 else None


def _normal(line):
    """Unit homogeneous line; a>=0, and exactly horizontal tangent points right."""
    dx, dy = line[1]-line[0]
    length = float(np.hypot(dx, dy))
    a, b = dy/length, -dx/length
    if a < 0 or abs(a) < 1e-12 and b > 0:
        a, b = -a, -b
    return np.asarray([a, b, -(a*line[0, 0]+b*line[0, 1])])


def _distance(normal, point):
    return float(np.dot(normal[:2], point)+normal[2])


def _overlap(first, second):
    tangent = (first[1]-first[0])/np.linalg.norm(first[1]-first[0])
    lo1, hi1 = sorted(first@tangent)
    lo2, hi2 = sorted(second@tangent)
    overlap = max(0., min(hi1,hi2)-max(lo1,lo2))/max(1., min(hi1-lo1,hi2-lo2))
    gap = max(0., max(lo1,lo2)-min(hi1,hi2))
    return float(overlap), float(gap)


def _same_tape_overlap(first, second, tolerance):
    """Compare only their measured overlap, not long extrapolations outside it."""
    n1,n2 = _normal(first),_normal(second)
    if np.dot(n1[:2],n2[:2]) < cos(radians(8)) or _overlap(first,second)[0] < .5:
        return False
    tangent = (first[1]-first[0])/np.linalg.norm(first[1]-first[0])
    interval1,interval2 = first@tangent,second@tangent
    lo,hi = max(min(interval1),min(interval2)),min(max(interval1),max(interval2))
    points = first[0]+(np.asarray([lo,hi])-interval1[0])[:,None]*tangent
    return max(abs(_distance(n2,point)) for point in points) <= tolerance


def _tape(gray, value, config):
    line = _line(value)
    if line is None or np.linalg.norm(line[1]-line[0]) < MIN_TAPE_LENGTH_PX:
        return None
    height, width = gray.shape
    if line[0, 1] < int(GROUND_TOP*height) or line[1, 1] >= int(GROUND_BOTTOM*height):
        return None
    vector = line[1]-line[0]
    normal = np.asarray([-vector[1], vector[0]])/np.linalg.norm(vector)
    points = line[0]+np.linspace(.1, .9, 12)[:, None]*vector
    offsets = np.arange(-18, 19)
    probes = np.rint(points[:, None, :]+offsets[None, :, None]*normal).astype(int)
    inside = ((probes[:, :, 0] >= 0) & (probes[:, :, 0] < width) &
              (probes[:, :, 1] >= 0) & (probes[:, :, 1] < height))
    profiles = (gray[np.clip(probes[:,:,1],0,height-1),np.clip(probes[:,:,0],0,width-1)] < 105) & inside
    widths, centres, centre_points = [], [], []
    for profile,valid_profile,point in zip(profiles,inside,points):
        anchors = np.flatnonzero(profile & (abs(offsets) <= 2))
        if not len(anchors):
            widths.append(0)
            continue
        middle = min(anchors, key=lambda index:abs(offsets[index]))
        lo = hi = int(middle)
        while lo and profile[lo-1]:
            lo -= 1
        while hi+1 < len(profile) and profile[hi+1]:
            hi += 1
        if lo == 0 or hi == len(profile)-1 or not valid_profile[lo-1] or not valid_profile[hi+1]:
            widths.append(0)  # The dark region has no measured light shoulder.
            continue
        widths.append(hi-lo+1)
        centre = (offsets[lo]+offsets[hi])/2
        centres.append(centre)
        centre_points.append(point+normal*centre)
    thickness = float(np.median(widths))
    thick_support = float(np.mean(np.asarray(widths) >= MIN_TAPE_THICKNESS_PX))
    required_support = getattr(config, 'junction_min_tape_support', .70)
    if thickness < MIN_TAPE_THICKNESS_PX or thick_support < required_support or not centres:
        return None
    # Refit this frame's measured tape centres. A Hough fit across opposite tape
    # edges otherwise invents an angle error even on a straight, wide strip.
    vx,vy,x,y = cv2.fitLine(np.asarray(centre_points,np.float32),cv2.DIST_L2,0,.01,.01).reshape(4)
    tangent,origin = np.asarray([vx,vy],float),np.asarray([x,y],float)
    line = _line(origin+((line-origin)@tangent)[:,None]*tangent)
    vector = line[1]-line[0]
    normal = np.asarray([-vector[1],vector[0]])/np.linalg.norm(vector)
    measured = _line_support(gray, line)
    if thickness > 8:
        # Near tape is wider: sample actual light shoulders outside its measured width.
        middle = line[0]+np.linspace(.1,.9,12)[:,None]*(line[1]-line[0])
        shoulder = thickness/2+3
        def sample(offset):
            p = np.rint(middle+normal*offset).astype(int)
            valid = (p[:,0]>=0)&(p[:,0]<width)&(p[:,1]>=0)&(p[:,1]<height)
            return gray[np.clip(p[:,1],0,height-1),np.clip(p[:,0],0,width-1)].astype(float), valid
        centre, valid = sample(0)
        above, va = sample(-shoulder)
        below, vb = sample(shoulder)
        valid &= va & vb
        if valid.sum() < 6:
            return None
        contrast = np.minimum(above,below)-centre
        measured.update(support=float(((centre[valid]<105)&(contrast[valid]>=8)).mean()),
                        contrast=float(np.median(contrast[valid])))
    if (measured['support'] < required_support or
            measured['contrast'] < getattr(config, 'junction_min_tape_contrast', 12)):
        return None
    return line, {**measured, 'thickness_px':thickness, 'thickness_support':thick_support,
                  'quality':min(measured['support'], thick_support)}


def _pair_reference(gray, lane, arms, config):
    if (arms or not lane or lane.get('source') == 'short_border_pair' or
            lane.get('shared_rows', 0) < getattr(config, 'junction_min_pair_rows', 12)):
        return None, None
    left, right = (_tape(gray, lane.get(side), config) for side in ('left', 'right'))
    if not left or not right:
        return None, None
    normals = [_normal(value[0]) for value in (left,right)]
    point = np.cross(*normals)
    row = float(point[1]/point[2]) if abs(point[2]) > 1e-6 else None
    x = float(point[0]/point[2]) if abs(point[2]) > 1e-6 else None
    height, width = gray.shape
    horizon = row if row is not None and -.25*height <= row <= .5*height and 0 <= x < width else None
    anchor = (config.reference_x_px,config.target_row_px)
    distances = {side:_distance(normal,anchor) for side,normal in zip(('left','right'),normals)}
    clearance = distances if distances['left'] > 4 and distances['right'] < -4 else None
    return horizon, clearance


def _candidate(line, quality, config):
    normal = _normal(line)
    distance = _distance(normal,(config.reference_x_px,config.target_row_px))
    role_known = normal[0] >= ROLE_MIN_NORMAL_X and abs(distance) > config.deadband_px
    probe = float((-normal[1]*config.target_row_px-normal[2])/normal[0]) if role_known else None
    return {'line':line.tolist(), 'normalized_line':normal.tolist(),
            'side':('left' if distance > 0 else 'right') if role_known else 'unknown',
            'x_probe_px':probe, 'slope':float(-normal[1]/normal[0]) if role_known else None,
            'signed_distance_px':distance, 'role_reliable':bool(role_known), **quality}


def _on_paper(line, boxes):
    points = line[0]+np.linspace(0,1,12)[:,None]*(line[1]-line[0])
    for box in boxes or ():
        if len(box) != 4 or not all(type(v) in (int,float) and isfinite(v) for v in box):
            continue
        x0,y0,x1,y1 = box
        inside = (points[:,0]>=x0-2)&(points[:,0]<=x1+2)&(points[:,1]>=y0-2)&(points[:,1]<=y1+2)
        if inside.mean() >= .5:
            return True
    return False


def _same_inlet(line, lane, arms):
    for side in arms:
        inlet = _line((lane or {}).get(side))
        if inlet is None:
            continue
        normal = _normal(inlet)
        if (abs(float(np.dot(normal[:2],_normal(line)[:2]))) >= cos(radians(8)) and
                max(abs(_distance(normal,point)) for point in line) <= 5 and _overlap(inlet,line)[0] >= .4):
            return True
    return False


def observe_turn_edges(gray, segments, lane, inlet_arms, config, *, paper_boxes=None):
    """Supplement current pixels below the TRACK ROI; never reuse a previous frame."""
    height, width = gray.shape
    mask = np.zeros_like(gray,dtype=np.uint8)
    top,bottom = int(GROUND_TOP*height),int(GROUND_BOTTOM*height)
    mask[top:bottom] = (gray[top:bottom]<95).astype(np.uint8)*255
    extra = cv2.HoughLinesP(mask,1,np.pi/180,12,minLineLength=MIN_TAPE_LENGTH_PX,maxLineGap=5)
    measured_segments = list(segments)+([] if extra is None else extra.reshape(-1,4).tolist())
    candidates, rejected_paper, rejected_inlet = [], 0, 0
    for segment in measured_segments:
        measured = _tape(gray,segment,config)
        if measured is None:
            continue
        line,quality = measured
        if _on_paper(line,paper_boxes):
            rejected_paper += 1
            continue
        if _same_inlet(line,lane,inlet_arms):
            rejected_inlet += 1
            continue
        candidates.append(_candidate(line,quality,config))
    unique = []
    for candidate in sorted(candidates,key=lambda item:(item['quality'],item['length_px']),reverse=True):
        line,normal = _line(candidate['line']),np.asarray(candidate['normalized_line'])
        for index,prior in enumerate(unique):
            other = _line(prior['line'])
            other_normal = np.asarray(prior['normalized_line'])
            aligned = normal if np.dot(normal[:2],other_normal[:2]) >= 0 else -normal
            if (np.dot(aligned[:2],other_normal[:2]) < cos(radians(8)) or
                    max(abs(_distance(other_normal,point)) for point in line) > 5 or
                    _overlap(other,line)[1] > MIN_TAPE_LENGTH_PX):
                continue
            points = np.concatenate((other,line)).astype(np.float32)
            vx,vy,x,y = cv2.fitLine(points,cv2.DIST_L2,0,.01,.01).reshape(4)
            tangent,origin = np.asarray([vx,vy],float),np.asarray([x,y],float)
            projections = (points-origin)@tangent
            extended = origin+np.asarray([min(projections),max(projections)])[:,None]*tangent
            clipped,first,last = cv2.clipLine((0,top,width,bottom-top),
                tuple(np.rint(extended[0]).astype(int).tolist()),tuple(np.rint(extended[1]).astype(int).tolist()))
            if not clipped:
                continue
            extended = [first,last]
            merged = _tape(gray,extended,config)
            if merged is not None and not _on_paper(merged[0],paper_boxes):
                unique[index] = _candidate(*merged,config)
                break
        else:
            unique.append(candidate)
    horizon,clearance = _pair_reference(gray,lane,inlet_arms,config)
    return {'candidates':unique,'horizon_row_px':horizon,'reference_clearance_px':clearance,
            'image_width_px':width,'image_height_px':height,'ground_roi_rows':[top,bottom-1],
            'inlet_connections_present':bool(inlet_arms),'paper_segments_rejected':rejected_paper,
            'inlet_segments_rejected':rejected_inlet,
            'reason':'MEASURED_TAPE_CANDIDATES' if unique else 'NO_SUPPORTED_TURN_EDGE'}


class TurnEdgeGuide:
    def __init__(self, config):
        self.config = config
        self.key = self.stamp = self.frame_id = None
        self._forget()

    def _forget(self):
        self.last = None
        self.confirmations = 0
        self.role = self.pending_role = None
        self.role_frames = 0
        self.aligned = False

    def _heading_parameters(self):
        gain = getattr(self.config, 'turn_gain_rad_s_per_px', None)
        gain = self.config.gain_rad_s_per_px if gain is None else gain
        limit = self.config.turn_yaw_rad_s
        # Clearance is meaningful only near the intended road orientation.
        threshold = max(self.config.deadband_px, ALIGNMENT_YAW_FRACTION*limit/gain)
        return gain, limit, threshold

    def _result(self, meta, action, reason, candidate=None, valid=False, reference_clearance_px=None):
        forward_max = self.config.turn_forward_m_s
        forward_min = min(forward_max,self.config.forward_m_s)
        gain, limit, alignment_threshold = self._heading_parameters()
        result = {'valid':valid, 'frame_id':meta.get('frame_id'), 'stream':meta.get('stream'),
                  'target_action':action, 'line':candidate['line'] if candidate else None,
                  'side':candidate['side'] if candidate else None, 'yaw_rad_s':0.,
                  'heading_error_px':candidate['error'] if candidate else None,
                  'heading_x_px':candidate['heading'] if candidate else None,
                  'normalized_line':candidate['normal'].tolist() if candidate else None,
                  'confirmation_frames':self.confirmations, 'reason':reason,
                  'lateral_valid':False,'offset_error_px':None,'target_distance_px':None,
                  'current_distance_px':candidate['distance'] if candidate else None,
                  'heading_yaw_rad_s':0.,'offset_yaw_rad_s':0.,
                  'offset_reference_source':'not_used','candidate_scores':getattr(self,'scores',[]),
                  'associated_equivalent_fits':candidate.get('equivalent_fit_count',1) if candidate else 0,
                  'forward_m_s':forward_min,'forward_scale':forward_min/forward_max,
                  'speed_reason':'SEARCH_TARGET_EDGE_SLOWLY',
                  'edge_quality':candidate['quality'] if candidate else None,
                  'control_phase':'SEARCH_TARGET_EDGE','heading_priority':False,
                  'alignment_threshold_px':alignment_threshold,'offset_weight':0.,
                  'role_confirmation_frames':self.role_frames,
                  'raw_offset_error_px':None,'raw_target_distance_px':None,'raw_reference_side':None}
        if valid:
            error = candidate['error']
            heading_priority = abs(error) > alignment_threshold
            result.update(heading_priority=heading_priority,
                          control_phase='TURN_IN_HEADING' if heading_priority else 'ALIGN_EDGE_SIDE')
            heading_yaw = 0. if abs(error) <= self.config.deadband_px else max(-limit,min(limit,gain*error))
            offset_yaw = 0.
            measured_role = candidate.get('role')
            raw_target, physical_side = None, None
            if measured_role and reference_clearance_px:
                physical_side = measured_role if action == 'left' else ('right' if measured_role == 'left' else 'left')
                target = reference_clearance_px.get(physical_side)
                if type(target) in (int,float) and isfinite(target):
                    target = float(target)*(1 if action == 'left' else -1)
                    if target*(1 if measured_role == 'left' else -1) > 0:
                        raw_target = target
                        result.update(raw_offset_error_px=candidate['distance']-target,
                                      raw_target_distance_px=target,raw_reference_side=physical_side)
            if candidate['normal'][0] < ROLE_MIN_NORMAL_X:
                result['offset_reference_source'] = 'near_horizontal_role_unknown'
            elif heading_priority:
                result['offset_reference_source'] = 'heading_alignment_required'
            elif candidate.get('role_conflict'):
                result['offset_reference_source'] = 'current_edge_side_changed'
            elif self.role is None or measured_role != self.role:
                result['offset_reference_source'] = 'edge_side_confirmation_pending'
            elif raw_target is not None:
                offset = result['raw_offset_error_px']
                weight = max(0.,min(1.,(alignment_threshold-abs(error))/
                    max(1e-6,alignment_threshold-self.config.deadband_px)))
                offset_yaw = 0. if abs(offset) <= self.config.deadband_px else weight*OFFSET_GAIN_RATIO*gain*offset
                result.update(lateral_valid=True,offset_error_px=offset,target_distance_px=raw_target,
                              reference_side=physical_side,offset_weight=weight,
                              offset_reference_source='observed_entry_pair_'+physical_side,
                              reason='EDGE_HEADING_AND_CLEARANCE_FEEDBACK',control_phase='FOLLOW_EDGE_CLEARANCE')
            else:
                result['offset_reference_source'] = 'entry_pair_reference_unavailable'
            total = heading_yaw+offset_yaw
            # Counter-steer only after this identity has reached/crossed alignment.
            lower = -OFFSET_GAIN_RATIO*limit if self.aligned else 0.
            sign = 1 if action == 'left' else -1
            result.update(yaw_rad_s=sign*max(lower,min(limit,total)),
                          heading_yaw_rad_s=sign*heading_yaw,offset_yaw_rad_s=sign*offset_yaw,
                          unclamped_total_yaw_rad_s=sign*total)
            heading_ratio = max(0.,abs(error)-self.config.deadband_px)/max(self.config.deadband_px,limit/gain)
            offset_ratio = (max(0.,abs(result['offset_error_px'])-self.config.deadband_px)/
                max(2*self.config.deadband_px,abs(result['target_distance_px'])/2)
                if result['lateral_valid'] else 0.)
            quality_scale = max(0.,min(1.,candidate['quality']))
            geometry_scale = quality_scale/(1+heading_ratio**2+offset_ratio**2)
            forward = forward_min+(forward_max-forward_min)*geometry_scale
            result.update(forward_m_s=forward,forward_scale=forward/forward_max,
                          heading_speed_ratio=heading_ratio,offset_speed_ratio=offset_ratio,
                          speed_reason=('ALIGNED_RECOVER_FORWARD' if geometry_scale == 1 else
                                        'SOFT_HEADING_CLEARANCE_SLOWDOWN' if result['lateral_valid'] else
                                        'SOFT_HEADING_SLOWDOWN'))
        return result

    def update(self, meta, observation, horizon_row_px, action, can_guide, *, reference_clearance_px=None):
        self.scores = []
        stamp, identity = meta.get('received_ns'), meta.get('frame_id')
        key = (meta.get('source'), meta.get('stream'), action)
        if type(stamp) is not int or action not in ('left', 'right'):
            self._forget()
            return self._result(meta, action, 'INVALID_FRAME_OR_ACTION')
        changed = self.key is not None and key != self.key
        self.key = key
        if changed:
            self._forget()
            self.stamp, self.frame_id = stamp, identity
            return self._result(meta, action, 'STREAM_OR_TARGET_CHANGED')
        if (self.stamp is not None and stamp <= self.stamp or
                identity is not None and self.frame_id is not None and identity == self.frame_id):
            return self._result(meta, action, 'REPEATED_FRAME')
        gap = self.stamp is not None and stamp-self.stamp > self.config.frame_max_ns
        self.stamp, self.frame_id = stamp, identity
        if gap:
            self._forget()
            return self._result(meta, action, 'FRAME_GAP')
        height, width = observation.get('image_height_px', 0), observation.get('image_width_px', 0)
        if not can_guide:
            self._forget()
            return self._result(meta, action, 'TURN_CONTEXT_REQUIRED')
        if (type(horizon_row_px) not in (float, int) or not isfinite(horizon_row_px) or
                width <= 0 or height <= 0 or not -.25*height <= horizon_row_px <= .5*height):
            self._forget()
            return self._result(meta, action, 'CONFIRMED_HORIZON_REQUIRED')
        candidates = []
        mirror = action == 'right'
        reference = width-1-self.config.reference_x_px if mirror else self.config.reference_x_px
        for measured in observation.get('candidates', ()):
            line = _line(measured.get('line'))
            if (line is None or np.linalg.norm(line[1]-line[0]) < MIN_TAPE_LENGTH_PX or
                    measured.get('quality', 0.) < self.config.junction_min_tape_support):
                continue
            canonical = line.copy()
            if mirror:
                canonical[:,0] = width-1-canonical[:,0]
                canonical = _line(canonical)
            normal = _normal(canonical)
            distance = _distance(normal,(reference,self.config.target_row_px))
            role = ('left' if distance > 0 else 'right') if normal[0] >= ROLE_MIN_NORMAL_X and abs(distance) > self.config.deadband_px else None
            heading = float((-normal[1]*horizon_row_px-normal[2])/normal[0]) if abs(normal[0]) > 1e-4 else None
            if mirror and heading is not None:
                heading = width-1-heading
            error = _distance(normal,(reference,horizon_row_px))
            quality = float(measured['quality'])
            if not isfinite(quality):
                continue
            candidates.append({'line':line.tolist(),'canonical_line':canonical,'normal':normal,
                               'side':measured.get('side','unknown'),'role':role,'distance':distance,
                               'heading':heading,'error':error,'quality':quality,
                               'length':float(np.linalg.norm(line[1]-line[0])),
                               'thickness':float(measured.get('thickness_px',MIN_TAPE_THICKNESS_PX))})
        ranked = []
        if self.last is not None:
            step = self.config.junction_history_max_step_px
            for candidate in candidates:
                angle = acos(float(np.clip(np.dot(candidate['normal'][:2],self.last['normal'][:2]),-1,1)))
                distance = abs(candidate['distance']-self.last['distance'])
                overlap,gap = _overlap(self.last['canonical_line'],candidate['canonical_line'])
                if angle > ASSOCIATION_MAX_ANGLE_RAD or distance > step or overlap < .1 and gap > 30:
                    continue
                candidate['score'] = (candidate['quality']+.5*overlap+
                    .3*(1-angle/ASSOCIATION_MAX_ANGLE_RAD)+.3*(1-distance/step)+.15*min(candidate['length']/width,1))
                candidate.update(association_angle_deg=float(np.degrees(angle)),
                                 association_distance_px=distance,observed_overlap=overlap)
                ranked.append(candidate)
        if not ranked:
            self._forget()
            for candidate in candidates:
                if candidate['error'] < -self.config.deadband_px:
                    continue
                candidate['score'] = (candidate['quality']+.25*min(candidate['length']/width,1)+
                    .1*bool(candidate['role'])+.2*(1-min(abs(candidate['error'])/height,1)))
                ranked.append(candidate)
        ranked.sort(key=lambda row:row['score'],reverse=True)
        self.scores = [{'side':row['side'],'score':row['score'],'quality':row['quality'],
                        'heading_error_px':row['error'],'line':row['line']} for row in ranked]
        close = [row for row in ranked[1:] if ranked[0]['score']-row['score'] < AMBIGUITY_SCORE_MARGIN] if ranked else []
        equivalent = bool(self.last is not None and ranked and close and all(
            _same_tape_overlap(ranked[0]['canonical_line'],row['canonical_line'],
                               max(3.,min(ranked[0]['thickness'],row['thickness'])/2)) for row in close))
        if not ranked or close and not equivalent:
            self._forget()
            return self._result(meta,action,'AMBIGUOUS_TURN_EDGE' if ranked else 'NO_ASSOCIATED_TURN_EDGE')
        if equivalent:
            # These are current, overlapping fits of the established tape, not a new identity.
            ranked[:1+len(close)] = sorted(ranked[:1+len(close)],
                key=lambda row:(row.get('association_distance_px',float('inf')),
                                row.get('association_angle_deg',float('inf')),-row['length']))
            ranked[0]['equivalent_fit_count'] = 1+len(close)
        candidate = ranked[0]
        previous_error = self.last['error'] if self.last else None
        self.confirmations += 1
        _, _, alignment_threshold = self._heading_parameters()
        candidate['role_conflict'] = self.role is not None and candidate['role'] != self.role
        if (abs(candidate['error']) > alignment_threshold or candidate['role'] is None):
            self.role = self.pending_role = None
            self.role_frames = 0
        else:
            if candidate['role_conflict']:
                self.role = None
                self.pending_role, self.role_frames = None, 0
            self.role_frames = self.role_frames+1 if self.pending_role == candidate['role'] else 1
            self.pending_role = candidate['role']
            if self.role_frames >= 2:
                self.role = candidate['role']
        self.last = candidate
        valid = self.confirmations >= 2
        if valid and (abs(candidate['error']) <= self.config.deadband_px or
                      previous_error is not None and previous_error >= 0 >= candidate['error']):
            self.aligned = True
        return self._result(meta, action, 'EDGE_HEADING_FEEDBACK' if valid else 'EDGE_CONFIRMATION_PENDING',
                            candidate, valid, reference_clearance_px)
