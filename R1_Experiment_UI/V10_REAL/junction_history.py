"""Observed single-T structure and boundary-exit history, without transport effects.

A restored snapshot supplies scene context for offline image comparison only. It
cannot supply the observed near-field boundary exit required for motion.
"""

from collections import deque
from copy import deepcopy
from math import isfinite


def _value(config, name, fallback):
    return getattr(config, name, fallback)


class JunctionHistory:
    def __init__(self, config):
        self.config = config
        self.observations = {side: deque(maxlen=2) for side in ('left', 'right')}
        self.motion_observations = {side: deque(maxlen=2) for side in ('left', 'right')}
        self.stream_key = None
        self.last_received_ns = self.last_frame_id = None
        self.restored_diagnostic = False
        self.boundary = None
        self.last_reset_reason = None

    def _reset_motion(self, reason):
        self.motion_observations = {side: deque(maxlen=2) for side in ('left', 'right')}
        self.boundary = None
        self.last_reset_reason = reason

    def _confirmed(self, records):
        return all(len(records[side]) >= 2 for side in ('left', 'right'))

    @staticmethod
    def _row(boundary):
        row = boundary.get('row_px')
        return float(row) if type(row) in (int, float) and isfinite(row) else None

    def _scene(self, jv, action):
        crossing = jv.get('crossing') or {}
        boundaries = [item for item in crossing.get('boundaries') or () if self._row(item) is not None]
        threshold = _value(self.config, 'junction_min_open_fraction', .8)
        side_open = crossing.get(action+'_open_fraction', 0.)
        open_fraction = crossing.get('open_fraction', 0.)
        clear = bool(crossing.get('foreground_clear') and not boundaries)
        entry_gone = not crossing.get('inlet_visible', True) and not crossing.get('pair_visible', True)
        target_open = bool(type(side_open) in (int, float) and side_open >= threshold)
        open_scene = bool(clear and entry_gone and target_open and open_fraction >= threshold)
        return crossing, boundaries, open_scene, target_open

    def _checkpoint_matches(self, crossing, boundary, chain, action):
        reference = _value(self.config, 'junction_visible_checkpoint', None)
        if not reference or not reference.get('verified_'+action):
            return False
        line = boundary.get('line') or ()
        if len(line) != 2 or abs(line[1][0]-line[0][0]) < 1:
            return False
        slope = (line[1][1]-line[0][1])/(line[1][0]-line[0][0])
        threshold = _value(self.config, 'junction_min_open_fraction', .8)
        return bool(chain['forward_progress_frames'] >= _value(self.config, 'junction_history_progress_frames', 2) and
                    reference['row_min_px'] <= self._row(boundary) <= reference['row_max_px'] and
                    boundary.get('span_px', abs(line[1][0]-line[0][0])) >= reference['min_span_px'] and
                    reference['slope_min'] <= slope <= reference['slope_max'] and
                    crossing.get('open_fraction', 0.) >= threshold and
                    crossing.get(action+'_open_fraction', 0.) >= threshold and
                    not crossing.get('inlet_visible', True) and not crossing.get('pair_visible', True))

    def _result(self, jv, action, *, candidate=False, ready=False, current_valid=False,
                diagnostic=False, reasons=()):
        crossing, _, open_scene, target_open = self._scene(jv, action)
        confirmed_exits = [side for side in ('left', 'right') if len(self.observations[side]) >= 2]
        history_confirmed = self._confirmed(self.observations)
        live_history = self._confirmed(self.motion_observations)
        selected = history_confirmed and action in confirmed_exits and target_open
        eligible = bool(not diagnostic and not self.restored_diagnostic and live_history and current_valid)
        last_seen = self.observations[action][-1] if action in self.observations and self.observations[action] else None
        return {'history_confirmed': history_confirmed, 'confirmed_exits': confirmed_exits,
                'selected_exit_supported': bool(selected and (diagnostic or current_valid)),
                'selected_exit_last_seen_ns': last_seen['received_ns'] if last_seen else None,
                'selected_exit_source': deepcopy(last_seen),
                'current_structure_valid': bool(current_valid),
                'candidate': bool(candidate), 'ready_to_turn': bool(ready and eligible),
                'confirmation_frames': ((self.boundary.get('checkpoint_frames', 0)
                                          if self.boundary.get('ready_source') == 'verified_visible_boundary_checkpoint'
                                          else self.boundary['absent_frames']) if self.boundary else 0),
                'diagnostic_only': bool(diagnostic or self.restored_diagnostic),
                'motion_eligible': eligible, 'requires_observed_boundary_exit': True,
                'boundary_history': deepcopy(self.boundary),
                'ready_source': self.boundary.get('ready_source') if ready and self.boundary else None,
                'checkpoint_reference_id': (_value(self.config, 'junction_visible_checkpoint', None) or {}).get('reference_id'),
                'open_scene': open_scene, 'target_open': target_open,
                'open_fraction': crossing.get('open_fraction'),
                'history_sources': {side: deepcopy(list(records)) for side, records in self.observations.items()},
                'last_reset_reason': self.last_reset_reason, 'reasons': list(reasons)}

    def update(self, meta, jv, action):
        stamp = meta['received_ns']
        frame_id = meta.get('frame_id')
        stream_key = (meta.get('stream'), meta.get('source'))
        if self.stream_key is not None and stream_key != self.stream_key:
            self.observations = {side: deque(maxlen=2) for side in ('left', 'right')}
            self._reset_motion('STREAM_CHANGED')
            self.last_received_ns = self.last_frame_id = None
        self.stream_key = stream_key
        fresh = ((self.last_received_ns is None or stamp > self.last_received_ns) and
                 (frame_id is None or self.last_frame_id is None or frame_id != self.last_frame_id))
        if not fresh:
            return self._result(jv, action, reasons=['REPEATED_OR_NONMONOTONIC_FRAME'])
        maximum_gap = _value(self.config, 'frame_max_ns', 100_000_000)
        if self.last_received_ns is not None and stamp-self.last_received_ns > maximum_gap:
            self._reset_motion('FRAME_GAP')
        self.last_received_ns, self.last_frame_id = stamp, frame_id

        for side in ('left', 'right'):
            outlet = (jv.get('exits') or {}).get(side) or {}
            if outlet.get('candidate') and outlet.get('connected') and outlet.get('dual_boundary'):
                observed = {'frame_id': frame_id, 'received_ns': stamp,
                            'stream': meta.get('stream'), 'source': meta.get('source'),
                            'outlet': deepcopy(outlet)}
                self.observations[side].append(observed)
                self.motion_observations[side].append(observed)

        crossing, boundaries, open_scene, target_open = self._scene(jv, action)
        if not self._confirmed(self.motion_observations):
            return self._result(jv, action, reasons=['T_STRUCTURE_HISTORY_INCOMPLETE'])
        if self.boundary is None:
            opposite = jv.get('opposite_boundary') or ()
            reference = float(opposite[0][1]) if opposite else None
            choices = sorted(boundaries, key=lambda b: abs(self._row(b)-reference) if reference is not None else self._row(b))
            if not choices:
                return self._result(jv, action, reasons=['NO_CURRENT_BOUNDARY_TO_ANCHOR'])
            chosen = choices[0]
            row = self._row(chosen)
            if reference is not None and abs(row-reference) > _value(self.config, 'junction_history_max_step_px', 24):
                return self._result(jv, action, reasons=['BOUNDARY_NOT_ASSOCIATED_WITH_T'])
            self.boundary = {'anchor_row_px': row, 'last_row_px': row, 'peak_row_px': row,
                             'anchor_frame_id': frame_id, 'anchor_received_ns': stamp,
                             'last_frame_id': frame_id, 'last_received_ns': stamp,
                             'forward_progress_px': 0., 'forward_progress_frames': 0,
                             'near_exit_seen': False, 'absent_frames': 0, 'checkpoint_frames': 0,
                             'ready_source': None, 'line': deepcopy(chosen.get('line'))}
            return self._result(jv, action, current_valid=True, reasons=['BOUNDARY_ANCHORED'])

        chain = self.boundary
        if stamp-chain['anchor_received_ns'] > _value(self.config, 'approach_timeout_s', 14.) * 1e9:
            self._reset_motion('STRUCTURE_CHAIN_EXPIRED')
            return self._result(jv, action, reasons=['STRUCTURE_CHAIN_EXPIRED'])
        if boundaries:
            chosen = min(boundaries, key=lambda item: abs(self._row(item)-chain['last_row_px']))
            row = self._row(chosen)
            delta = row-chain['last_row_px']
            if not (-_value(self.config, 'junction_history_reverse_tolerance_px', 3) <= delta <=
                    _value(self.config, 'junction_history_max_step_px', 24)):
                self._reset_motion('BOUNDARY_ASSOCIATION_LOST')
                return self._result(jv, action, reasons=['BOUNDARY_ASSOCIATION_LOST'])
            chain.update(last_row_px=row, peak_row_px=max(row, chain['peak_row_px']),
                         last_frame_id=frame_id, last_received_ns=stamp, absent_frames=0,
                         line=deepcopy(chosen.get('line')))
            if delta > 0:
                chain['forward_progress_px'] += delta
                chain['forward_progress_frames'] += 1
            height = crossing.get('image_height_px', 240)
            exit_row = _value(self.config, 'junction_boundary_exit_fraction', .82)*height
            line_max_row = max((point[1] for point in chosen.get('line') or ()), default=row)
            if max(row, line_max_row) >= exit_row and chain['forward_progress_frames'] >= _value(
                    self.config, 'junction_history_progress_frames', 2):
                chain['near_exit_seen'] = True
                chain['near_exit_frame_id'] = frame_id
                chain['near_exit_received_ns'] = stamp
            matched = self._checkpoint_matches(crossing, chosen, chain, action)
            chain['checkpoint_frames'] = chain.get('checkpoint_frames', 0)+1 if matched else 0
            chain['ready_source'] = 'verified_visible_boundary_checkpoint' if matched else None
            ready = chain['checkpoint_frames'] >= _value(self.config, 'junction_history_confirm_frames', 2)
            if matched:
                return self._result(jv, action, candidate=True, ready=ready, current_valid=True,
                                    reasons=['VERIFIED_VISIBLE_BOUNDARY_CHECKPOINT' if ready else 'VISIBLE_BOUNDARY_CHECKPOINT_PENDING'])
            return self._result(jv, action, current_valid=True, reasons=['OBSERVED_BOUNDARY_STILL_VISIBLE'])

        if not chain['near_exit_seen']:
            self._reset_motion('BOUNDARY_DISAPPEARED_BEFORE_OBSERVED_EXIT')
            return self._result(jv, action, reasons=['BOUNDARY_DISAPPEARED_BEFORE_OBSERVED_EXIT'])
        if not open_scene or not target_open:
            chain['absent_frames'] = 0
            return self._result(jv, action, reasons=['CURRENT_OPENING_NOT_SUPPORTED'])
        chain['absent_frames'] += 1
        chain['checkpoint_frames'] = 0
        chain['ready_source'] = 'observed_boundary_exit'
        chain['last_frame_id'], chain['last_received_ns'] = frame_id, stamp
        ready = chain['absent_frames'] >= _value(self.config, 'junction_history_confirm_frames', 2)
        return self._result(jv, action, candidate=True, ready=ready, current_valid=True,
                            reasons=['OBSERVED_BOUNDARY_EXIT_CONFIRMED' if ready else 'OBSERVED_BOUNDARY_EXIT_PENDING'])

    def assess(self, jv, action, diagnostic=True):
        # A snapshot is context, never a substitute for a new observed exit chain.
        _, _, open_scene, target_open = self._scene(jv, action)
        candidate = self._confirmed(self.observations) and open_scene and target_open
        return self._result(jv, action, candidate=candidate, diagnostic=True,
                            reasons=['HISTORY_SUPPORTED_OPENING_APPEARANCE' if candidate else 'CURRENT_OPENING_NOT_SUPPORTED'])

    def snapshot(self):
        return {'version': 'R1-T-history-1', 'diagnostic_only': True,
                'observations': {side: deepcopy(list(records)) for side, records in self.observations.items()},
                'stream_key': list(self.stream_key) if self.stream_key is not None else None,
                'last_received_ns': self.last_received_ns, 'last_frame_id': self.last_frame_id,
                'boundary_history': deepcopy(self.boundary), 'last_reset_reason': self.last_reset_reason}

    @classmethod
    def from_snapshot(cls, config, snapshot):
        result = cls(config)
        result.observations = {side: deque(deepcopy((snapshot.get('observations') or {}).get(side) or ()), maxlen=2)
                               for side in ('left', 'right')}
        result.stream_key = tuple(snapshot['stream_key']) if snapshot.get('stream_key') is not None else None
        result.last_received_ns, result.last_frame_id = snapshot.get('last_received_ns'), snapshot.get('last_frame_id')
        result.boundary = deepcopy(snapshot.get('boundary_history'))
        result.last_reset_reason = snapshot.get('last_reset_reason')
        result.restored_diagnostic = True
        return result
