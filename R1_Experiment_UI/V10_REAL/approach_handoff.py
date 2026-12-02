"""Inlet-to-APPROACH handoff from observed connections, never TURN permission."""
from collections import deque
from copy import deepcopy
from math import isfinite
from statistics import median


def number(value):
    return type(value) in (int, float) and isfinite(value)


def point(value):
    return isinstance(value, (tuple, list)) and len(value) == 2 and all(number(v) for v in value)


def line(value):
    return isinstance(value, (tuple, list)) and len(value) == 2 and all(point(p) for p in value)


class ApproachHandoff:
    def __init__(self, config):
        self.config = config
        self.key = self.stamp = self.frame_id = None
        self.reset('NEW_TRIAL')

    def reset(self, reason):
        self.samples = deque(maxlen=5)
        self.inlet_sources = deque(maxlen=2)
        self.inlet_seen = False
        self.inlet_shared_rows = 0
        self.admitted = False
        self.anchor = {}
        self.boundaries = deque(maxlen=2)
        self.result = {}
        self.reset_reason = reason

    def resume_after_pause(self):
        # Existing admission may be reobserved after Lab's scene-match check;
        # old votes cannot admit a TRACK frame or count as new progress.
        if not self.admitted:
            self.reset('OPERATOR_RESUME')
        else:
            self.samples.clear()
            self.boundaries.clear()
            self.reset_reason = 'OPERATOR_RESUME_REQUIRES_REOBSERVATION'
        self.stamp = self.frame_id = None

    def admit(self):
        if self.result.get('ready_to_approach'):
            self.admitted = True

    def _arms(self, observation):
        accepted = {}
        for side, arm in (observation.get('inlet_arms') or {}).items():
            corner, segment, end = arm.get('corner'), arm.get('arm'), arm.get('inlet_end')
            if (side not in ('left', 'right') or not point(corner) or not line(segment) or not point(end) or
                    abs(segment[1][0]-segment[0][0]) < self.config.junction_min_arm_span_px or
                    max(abs(a-b) for a,b in zip(corner,end)) > self.config.junction_history_max_step_px):
                continue
            outward = (min(p[0] for p in segment) < corner[0] if side == 'left' else
                       max(p[0] for p in segment) > corner[0])
            if outward:
                accepted[side] = deepcopy(arm)
        return accepted

    def update(self, meta, vision, tracking):
        stamp, identity = meta['received_ns'], meta.get('frame_id')
        key = (meta.get('source'), meta.get('stream'))
        if self.key is not None and key != self.key:
            self.reset('STREAM_CHANGED')
            self.stamp = self.frame_id = None
        if self.stamp is not None and (stamp <= self.stamp or identity is not None and identity == self.frame_id):
            return {**self.result, 'ready_to_approach':False, 'new_observation':False, 'reason':'REPEATED_FRAME'}
        if self.stamp is not None and stamp-self.stamp > self.config.frame_max_ns:
            self.reset('FRAME_GAP')
        self.key, self.stamp, self.frame_id = key, stamp, identity
        lane = vision.get('image_plane') or {}
        features = vision.get('ibvs_features') or {}
        arms = self._arms(vision)
        shared = lane.get('shared_rows')
        full_pair = bool(tracking and features.get('reason') is None and
                         lane.get('source') != 'short_border_pair' and line(lane.get('left')) and
                         line(lane.get('right')) and number(shared) and shared >= self.config.junction_min_pair_rows)
        previous_pair = self.inlet_sources[-1] if self.inlet_sources else None
        continuous_pair = bool(full_pair and previous_pair and
                               0 <= stamp-previous_pair['received_ns'] <= self.config.frame_max_ns and
                               all(max(abs(a-b) for a,b in zip(lane[side][1],previous_pair[side][1])) <=
                                   self.config.junction_history_max_step_px for side in ('left','right')))
        if full_pair:
            self.inlet_sources.append({'frame_id':identity, 'received_ns':stamp, 'shared_rows':shared,
                                       'left':deepcopy(lane['left']), 'right':deepcopy(lane['right'])})
            self.inlet_shared_rows = max(self.inlet_shared_rows, shared)
            self.inlet_seen = self.inlet_seen or len(self.inlet_sources) >= 2
        if self.anchor and any(side in self.anchor and
                               max(abs(a-b) for a,b in zip(row['corner'],self.anchor[side]['corner'])) >
                               self.config.junction_history_max_step_px for side,row in arms.items()):
            self.samples.clear()
            self.boundaries.clear()
            self.anchor.clear()
            self.admitted = False
            self.reset_reason = 'CONNECTION_ASSOCIATION_LOST'
        sample = {'frame_id':identity, 'received_ns':stamp, 'arms':arms,
                  'lane_source':lane.get('source'), 'shared_rows':shared, 'transition':None}
        self.samples.append(sample)
        sources = {side:[row for row in self.samples if side in row['arms']] for side in ('left','right')}
        latest = {side:rows[-1] for side,rows in sources.items() if rows}
        recent = (len(latest) == 2 and all(0 <= stamp-row['received_ns'] <= self.config.frame_max_ns
                                          for row in latest.values()))
        corners = {side:row['arms'][side]['corner'] for side,row in latest.items()}
        width = (vision.get('turn_edges') or {}).get('image_width_px', 320)
        aligned = bool(recent and abs(corners['left'][1]-corners['right'][1]) <= 8 and
                       corners['right'][0]-corners['left'][0] >= .5*width)
        repeated_connections = aligned and all(len(rows) >= 2 for rows in sources.values())
        if repeated_connections:
            self.anchor = {side:{'corner':deepcopy(corners[side]), 'frame_id':latest[side]['frame_id'],
                                'received_ns':latest[side]['received_ns']} for side in ('left','right')}
        transverse = vision.get('pixel_transverse') or {}
        ends = vision.get('inlet_paired_ends') or (transverse if transverse.get('kind') == 'paired_tape_ends' else {})
        end_row = ends.get('row_px')
        ends_valid = bool(aligned and number(end_row) and
                          all(abs(end_row-corner[1]) <= 8 for corner in corners.values()))
        short = bool(aligned and lane.get('source') == 'short_border_pair' and
                     line(lane.get('left')) and line(lane.get('right')) and number(shared) and
                     0 < shared < self.inlet_shared_rows)
        short_previous = next((row for row in reversed(list(self.samples)[:-1])
                               if row['lane_source'] == 'short_border_pair' and number(row['shared_rows'])), None)
        short = short and (short_previous is None or shared <= short_previous['shared_rows'])
        boundary = vision.get('pixel_opposite_tape') or (transverse if transverse.get('kind') in
                    ('far_opposite_trace','far_opposite_tape') else {})
        boundary_row = boundary.get('row_px')
        boundary_valid = False
        if number(boundary_row):
            associated = aligned and boundary_row <= min(corner[1] for corner in corners.values())-self.config.junction_min_boundary_gap_px
            continuing = bool(len(self.boundaries) == 2 and
                              0 <= stamp-self.boundaries[-1]['received_ns'] <= self.config.frame_max_ns and
                              abs(boundary_row-self.boundaries[-1]['row_px']) <= 4)
            if (associated or continuing) and (not self.boundaries or abs(boundary_row-self.boundaries[-1]['row_px']) <= 4):
                self.boundaries.append({'frame_id':identity,'received_ns':stamp,'row_px':boundary_row,
                                        'kind':boundary.get('kind')})
                boundary_valid = len(self.boundaries) == 2
            else:
                self.boundaries.clear()
        if ends_valid:
            sample['transition'] = {'kind':'associated_paired_tape_ends','row_px':end_row,'raw':deepcopy(ends)}
        elif short:
            sample['transition'] = {'kind':'contracted_short_inlet_pair','shared_rows':shared}
        elif boundary_valid and aligned:
            sample['transition'] = {'kind':'associated_opposite_boundary','row_px':boundary_row,
                                    'raw':deepcopy(boundary)}
        transitions = [row for row in self.samples if row['transition']]
        contracted_feedback = bool(number(shared) and 0 < shared < self.inlet_shared_rows and
                                   (lane.get('source') == 'short_border_pair' or
                                    features.get('reason') in ('ROWS_UNSUPPORTED','SHORT_BORDER_TAPE_PAIR') or
                                    shared < self.config.junction_min_pair_rows))
        ready = bool(self.inlet_seen and repeated_connections and contracted_feedback and
                     len(transitions) >= 2 and sample['transition'])
        current_connection = bool(aligned and arms)
        # A previously confirmed edge may bridge at most the configured fresh
        # image interval; missing measurements never count as forward progress.
        recent_boundary = bool(len(self.boundaries) == 2 and
                               0 <= stamp-self.boundaries[-1]['received_ns'] <= self.config.frame_max_ns)
        maintain = bool(self.admitted and (current_connection or continuous_pair or boundary_valid or recent_boundary))
        progress = None
        if len(arms) == 2 and abs(arms['left']['corner'][1]-arms['right']['corner'][1]) <= 8:
            progress = {'kind':'observed_inlet_corners', 'row_px':median(row['corner'][1] for row in arms.values())}
        elif ends_valid:
            progress = {'kind':'observed_paired_ends', 'row_px':end_row}
        reason = ('OBSERVED_CONNECTIONS_AND_ENTRANCE_CHANGE' if ready else
                  'CURRENT_ASSOCIATED_APPROACH_STRUCTURE' if maintain else
                  'INLET_PAIR_HISTORY_REQUIRED' if not self.inlet_seen else
                  'REPEATED_BILATERAL_CONNECTIONS_REQUIRED' if not repeated_connections else
                  'REPEATED_ASSOCIATED_ENTRANCE_CHANGE_REQUIRED')
        self.result = {'ready_to_approach':ready,'maintain_approach':maintain,'admitted':self.admitted,
                       'allows_turn':False,'allows_exit_history':False,'new_observation':True,'reason':reason,
                       'reset_reason':self.reset_reason,'inlet_pair_sources':deepcopy(list(self.inlet_sources)),
                       'contracted_inlet_feedback':contracted_feedback,
                       'continuous_full_inlet_pair':continuous_pair,
                       'connection_counts':{side:len(rows) for side,rows in sources.items()},
                       'transition_frames':[row['frame_id'] for row in transitions],
                       'observations':deepcopy(list(self.samples)), 'boundary_sources':deepcopy(list(self.boundaries)),
                       'progress':progress,'current_boundary_observed':boundary_valid}
        return self.result
