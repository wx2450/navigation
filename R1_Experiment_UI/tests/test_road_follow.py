"""Verify pixel steering and the single real-transport path with an in-memory receiver."""

from dataclasses import replace
from pathlib import Path
import tempfile
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from test_motion_capture import Loopback, LoopbackClock, XYZCar, offline_rig, until
from V10_REAL.image_plane import search_short_border_pair
from V10_REAL.junction_history import JunctionHistory
from V10_REAL.road_follow import DEFAULT_ROAD_CONFIG, JunctionRoute, RoadFollower, propose
from V10_REAL.scene_edges import far_opposite_band, inlet_tape_arms, transverse_band
from motion import Authority, Scope, ROAD_FOLLOW_PHASE


def vision_at(center):
    samples = [{'row':124, 'center':center}] if center is not None else []
    return {'ibvs_features': {'samples':samples}}


def inlet_at(center=162., sides=('left', 'right')):
    return {**vision_at(center), 'inlet_arms':{side: {'corner':(40, 115)} for side in sides},
            'junction_visual': {'reacquire': {'dual_boundary': center is not None, 'inlet_like': True}}}


def turn_position_at(row=145, exits=('left', 'right')):
    """Explicit geometry fixture; a row value by itself is never the position label."""
    return {**vision_at(None), 'pixel_transverse': {'row_px': row}, 'junction_visual': {
        'position': {'candidate': True, 'near_corners': True, 'mode': 'connected_corners_near',
                     'reasons': ['fixture_connected_corners_and_two_boundaries']},
        'exits': {side: {'candidate': True, 'connected': True, 'dual_boundary': True} for side in exits},
        'reacquire': {'dual_boundary': False, 'inlet_like': True}}}


def history_scene(row, *, structure=False, center=None, open_fraction=.95, left_open=.95, right_open=.95):
    """Pixel-feature fixture for an observed T boundary; no fixed-row arrival label."""
    frame = inlet_at(center) if center is not None else vision_at(None)
    boundaries = ([{'line': [[0, row], [319, row]], 'row_px': row,
                    'support': 1., 'contrast': 30., 'span_px':319}] if row is not None else [])
    frame['junction_visual'] = {
        'exits': {side: {'candidate': True, 'connected': True, 'dual_boundary': True,
                         'outlet': 'north' if side == 'left' else 'south'}
                  for side in ('left', 'right')} if structure else {},
        'opposite_boundary': [[0, row], [319, row]] if row is not None else None,
        'crossing': {'boundaries': boundaries, 'open_fraction': open_fraction,
                     'left_open_fraction': left_open, 'right_open_fraction': right_open,
                     'inlet_visible': structure, 'pair_visible': center is not None,
                     'foreground_clear': not boundaries, 'image_height_px': 240},
        'reacquire': {'dual_boundary': center is not None, 'inlet_like': structure}}
    if row is not None:
        frame['pixel_transverse'] = {'row_px':row, 'kind':'far_opposite_tape'}
    return frame


def observed_exit_sequence():
    return [inlet_at(), inlet_at(), history_scene(94, structure=True, center=162.),
            history_scene(95, structure=True)] + [history_scene(row) for row in (115, 135, 155, 175, 195, 202, None, None)]


def outlet_at(center=164., direction='LEFT', *, dual=True, inlet_like=False, width=180., dx=8.):
    """Software phase fixture; direction is supplied by a mocked image-motion matcher."""
    return {**vision_at(center if dual else None), 'junction_visual': {
        'reacquire': {'dual_boundary': dual, 'continuity_ok': dual, 'inlet_like': inlet_like,
                      'center_x_px': center, 'width_px': width},
        '_fixture_motion': {'direction_hint': direction, 'dx_px': dx, 'match_count': 12, 'coherent_fraction': 1.}}}


def fixture_motion(_previous, current, _config):
    return current.get('_fixture_motion') or {}


def acknowledgements(client, event):
    return [row for row in client.events() if row['event'] == event and row.get('request_id')]


class RoadFollowTest(unittest.TestCase):
    def test_inlet_arms_require_a_black_connection_on_each_side(self):
        gray = np.full((240, 320), 155, dtype=np.uint8)
        lane = {'left':((80, 116), (40, 174)), 'right':((240, 116), (280, 174))}
        for boundary in lane.values():
            cv2.line(gray, *boundary, 30, 3)
        cv2.line(gray, (30, 116), (80, 116), 30, 3)
        cv2.line(gray, (240, 116), (290, 116), 30, 3)
        self.assertEqual(set(inlet_tape_arms(gray, lane)), {'left', 'right'})
        # Both horizontal candidates remain nearby, but the right one no longer reaches its inlet.
        gray[112:120, 246:250] = 155
        self.assertEqual(set(inlet_tape_arms(gray, lane)), {'left'})

    def test_junction_config_topology_and_bounded_link(self):
        with self.assertRaises(ValueError):
            JunctionRoute('REAL_MAP_V1', 'west', 'straight')
        self.assertEqual(JunctionRoute('REAL_MAP_V1', 'north', 'straight').outlet, 'south')
        for layout, action, sign in (('REAL_MAP_V1', 'left', 1), ('REAL_MAP_V1', 'right', -1),
                                     ('CROSS_FIXTURE', 'left', 1), ('CROSS_FIXTURE', 'right', -1),
                                     ('CROSS_FIXTURE', 'straight', 0)):
            with self.subTest(layout=layout, action=action):
                config = replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute(layout, 'west', action),
                                 turn_search_after_s=.3, straight_search_after_s=.3, exit_follow_s=.3)
                follower = RoadFollower(config)
                def evaluate(ms, frame):
                    stamp = ms * 1_000_000
                    with patch('V10_REAL.road_follow.visual_motion', side_effect=fixture_motion):
                        return follower.update({'frame_id': ms, 'received_ns': stamp, 'source': 'offline_fixture'}, frame, stamp)
                if config.route.is_west_t:
                    follower = self._turn_fixture(action, config)
                    crossing = evaluate(160, history_scene(None))
                else:
                    self.assertEqual(evaluate(0,inlet_at())['state'], 'TRACK')
                    self.assertEqual(evaluate(35,inlet_at())['state'], 'TRACK')
                    mark = {'pixel_transverse': {'row_px':145}, **vision_at(None)}
                    first_marker = evaluate(60,mark)
                    self.assertEqual(first_marker['state'], 'APPROACH')
                    self.assertEqual(first_marker['entry_confirm_frames'], 0)
                    self.assertEqual(first_marker['proposal_si'], (config.approach_m_s, 0., 0.))
                    self.assertEqual(evaluate(110,mark)['entry_confirm_frames'], 1)
                    self.assertEqual(evaluate(110,mark)['entry_confirm_frames'], 1)
                    crossing = evaluate(160,mark)
                self.assertEqual(crossing['state'], 'TURN' if sign else 'CROSS')
                self.assertEqual(crossing['command_source'], 'bounded_link')
                bounded = evaluate(210,outlet_at(direction=action.upper(),dual=False) if config.route.is_west_t else vision_at(None))
                self.assertEqual(bounded['state_deadline_ns'], crossing['state_deadline_ns'])
                self.assertEqual(bounded['proposal_si'][1], 0)
                self.assertEqual(bounded['proposal_si'][2], sign * config.turn_yaw_rad_s)
                observed = outlet_at(direction=action.upper()) if config.route.is_west_t else vision_at(164)
                reacquire = evaluate(470,observed)
                self.assertEqual(reacquire['state'], 'REACQUIRE')
                self.assertEqual(evaluate(470,observed)['reacquired_frames'], 1)
                evaluate(520,observed)
                after = evaluate(570,observed)
                self.assertEqual(after['state'], 'TRACK')
                self.assertTrue(after['junction_complete'])
                next_drive = evaluate(820,observed)
                self.assertEqual(next_drive['state_deadline_ns'],870_000_000)
                self.assertEqual(next_drive['proposal_si'][0], config.forward_m_s)
                self.assertEqual(evaluate(870,observed)['state'], 'EXIT_TRACK_LIMIT')

    def test_bad_frame_and_transition_timeout_stop_even_with_a_route(self):
        config = replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1','west','left'),
                         turn_search_after_s=.2, turn_timeout_s=.4)
        for error in ('DECODE_FAILED', 'TURN_TIMEOUT'):
            with self.subTest(error=error):
                follower = self._turn_fixture('left', config)
                stamp = 555_000_000 if error == 'TURN_TIMEOUT' else 180_000_000
                bad = {'error':'bad JPEG'} if error == 'DECODE_FAILED' else vision_at(None)
                decision = follower.update({'received_ns':stamp},bad,stamp)
                self.assertEqual(decision['state'],error)
                self.assertIsNone(decision['command_source'])
                self.assertEqual(decision['proposal_si'],(0.,0.,0.))

    def test_inlet_start_and_partial_marks_cannot_skip_approach(self):
        config = replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1','west','left'))
        partial = {'pixel_transverse': {'row_px':145, 'kind':'paired_tape_ends'}}
        full = {**turn_position_at(), 'pixel_transverse': {'row_px':145, 'kind':'transverse_tape_candidate'}}
        follower = RoadFollower(config)
        self.assertEqual(follower.update({'received_ns':0}, partial, 0)['state'], 'ROAD_SUPPORT_MISSING')
        follower = RoadFollower(config)
        self.assertEqual(follower.update({'received_ns':0}, full, 0)['state'], 'START_BEFORE_JUNCTION_REQUIRED')
        follower = RoadFollower(config)
        far = {'pixel_transverse':{'row_px':109, 'kind':'far_opposite_tape'}}
        sequence = [(inlet_at(), 'TRACK'), ({**partial, **inlet_at()}, 'TRACK'),
                    (full, 'APPROACH'), (full, 'APPROACH'), (far, 'APPROACH'),
                    (full, 'APPROACH'), (full, 'APPROACH')]
        for step, (observed, expected) in enumerate(sequence):
            stamp = step * 50_000_000
            self.assertEqual(follower.update({'received_ns':stamp}, observed, stamp)['state'], expected)

    def test_thin_crossbar_still_requires_support_across_the_image(self):
        scene = np.full((240, 320, 3), 150, dtype=np.uint8)
        for col in range(320):
            scene[106 + col // 110, col] = 112
        self.assertIsNone(transverse_band(scene, first_row=82))
        found = transverse_band(scene, first_row=82, thin_from_row=102)
        self.assertEqual(found['kind'], 'transverse_tape_candidate')
        self.assertLessEqual(abs(found['row_px']-107), 1)
        scene[:, 55:265] = 150
        self.assertIsNone(transverse_band(scene, first_row=82, thin_from_row=102))

    def test_far_opposite_tape_bridges_only_into_approach(self):
        config = replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1','west','left'),
                         junction_enter_row_px=110)
        follower = RoadFollower(config)
        short_pair = {'image_plane':{'center_x_px':162., 'row':124, 'source':'short_border_pair'}}
        weak = {'pixel_transverse':{'row_px':94,'kind':'far_opposite_tape'}}
        trace = {'pixel_transverse':{'row_px':95,'kind':'far_opposite_trace'}}
        sequence = [(inlet_at(), 'TRACK'), (inlet_at(), 'TRACK'), ({**short_pair, **weak}, 'TRACK'),
                    (short_pair, 'TRACK'), (weak, 'APPROACH'), (trace, 'APPROACH'),
                    ({'pixel_transverse':{'row_px':109,'kind':'far_opposite_tape'}}, 'APPROACH'),
                    (turn_position_at(110), 'APPROACH'), (turn_position_at(111), 'APPROACH')]
        for i, (observed, expected) in enumerate(sequence):
            stamp = i*50_000_000
            self.assertEqual(follower.update({'received_ns':stamp},observed,stamp)['state'], expected)

    def test_west_approach_rejects_a_separate_transverse_candidate(self):
        config = replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1', 'west', 'left'),
                         junction_enter_row_px=110, stop_at_turn_position=True)
        for same_tape_remains_visible in (False, True):
            with self.subTest(same_tape_remains_visible=same_tape_remains_visible):
                follower = RoadFollower(config)
                far = {'row_px':96, 'kind':'far_opposite_tape'}
                wrong = {'row_px':186, 'kind':'transverse_tape_candidate'}
                frames = [inlet_at(), inlet_at(), {**inlet_at(), 'pixel_transverse':far}, {'pixel_transverse':far}]
                observed = {'pixel_transverse':wrong}
                if same_tape_remains_visible:
                    observed['pixel_opposite_tape'] = far
                frames.extend([observed, observed])
                for index, frame in enumerate(frames):
                    stamp = index * 80_000_000
                    decision = follower.update({'received_ns':stamp}, frame, stamp)
                expected = 'APPROACH' if same_tape_remains_visible else 'APPROACH_JUNCTION_EVIDENCE_LOST'
                self.assertEqual(decision['state'], expected)
                if same_tape_remains_visible:
                    self.assertEqual(decision['entry_confirm_frames'], 0)
                    self.assertEqual(decision['rejected_opposite_row_px'], 186)
                    self.assertEqual(decision['opposite_tape']['row_px'], 96)
                else:
                    self.assertEqual(decision['proposal_si'], (0., 0., 0.))

    def test_far_edge_with_one_faint_quarter_is_only_a_weak_trace(self):
        gray = np.full((240, 320), 155, dtype=np.uint8)
        gray[95:97, 69:] = 129
        trace = far_opposite_band(np.repeat(gray[:, :, None], 3, axis=2), gray)
        self.assertEqual(trace['kind'], 'far_opposite_trace')
        self.assertLessEqual(abs(trace['row_px'] - 95), 1)
        self.assertLess(trace['least_quarter_support'], .30)
        gray[95:97, :81] = 155
        edge_trace = far_opposite_band(np.repeat(gray[:, :, None], 3, axis=2), gray)
        self.assertEqual(edge_trace['kind'], 'far_opposite_trace')
        self.assertLess(edge_trace['least_quarter_support'], .15)
        gray[95:97, :88] = 155
        self.assertIsNone(far_opposite_band(np.repeat(gray[:, :, None], 3, axis=2), gray))
        gray[95:97, :] = 129
        gray[95:97, 88:153] = 155
        trace = far_opposite_band(np.repeat(gray[:, :, None], 3, axis=2), gray)
        self.assertEqual(trace['kind'], 'far_opposite_trace')
        self.assertLess(trace['least_quarter_support'], .15)
        gray[95:97, 88:160] = 155
        self.assertIsNone(far_opposite_band(np.repeat(gray[:, :, None], 3, axis=2), gray))
        gray[95:, :] = 129
        self.assertIsNone(far_opposite_band(np.repeat(gray[:, :, None], 3, axis=2), gray))

    def test_weak_tape_continuity_stays_anchored_to_the_last_strong_row(self):
        config = replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1','west','left'), frame_max_ms=200)
        follower = RoadFollower(config)
        far = {'pixel_transverse':{'row_px':94, 'kind':'far_opposite_tape'}}
        samples = [(0, inlet_at()), (50, inlet_at()), (100, {**inlet_at(), **far}), (150, far)]
        for stamp, row in ((250, 95), (350, 96), (450, 96), (550, 97)):
            samples.append((stamp, {'pixel_transverse':{'row_px':row, 'kind':'far_opposite_trace'}}))
        states = []
        for stamp, vision in samples:
            time_ns = stamp * 1_000_000
            states.append(follower.update({'received_ns':time_ns}, vision, time_ns)['state'])
        self.assertEqual(states[3:7], ['APPROACH'] * 4)
        self.assertEqual(states[7], 'APPROACH_JUNCTION_EVIDENCE_LOST')

    def test_sloped_far_edge_requires_all_four_quarters(self):
        gray = np.full((240, 320), 155, dtype=np.uint8)
        cv2.line(gray, (16,94), (303,98), 125, 1)
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        self.assertEqual(far_opposite_band(rgb, gray)['kind'], 'far_opposite_tape')
        gray[90:107, :88] = 155
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        self.assertIsNone(far_opposite_band(rgb, gray))

    def test_brighter_far_band_only_sustains_an_anchored_trace(self):
        gray = np.full((240, 320), 155, dtype=np.uint8)
        gray[95:97, :] = 143
        trace = far_opposite_band(np.repeat(gray[:, :, None], 3, axis=2), gray)
        self.assertEqual(trace['kind'], 'far_opposite_trace')
        self.assertLessEqual(abs(trace['row_px'] - 95), 1)
        gray[95:97, 88:160] = 155
        self.assertIsNone(far_opposite_band(np.repeat(gray[:, :, None], 3, axis=2), gray))

    def test_warm_far_band_requires_bilateral_contrast_across_the_image(self):
        rgb = np.full((240, 320, 3), 165, dtype=np.uint8)
        for tint in ((158, 130, 115), (165, 120, 110)):
            rgb[96:] = 165
            rgb[96:98] = tint
            trace = far_opposite_band(rgb, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
            self.assertEqual(trace['kind'], 'far_opposite_trace')
            rgb[96:, :] = tint
            self.assertIsNone(far_opposite_band(rgb, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)))

    def test_connected_corners_sustain_approach_without_confirming_turn_position(self):
        config = replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1', 'west', 'left'),
                         junction_enter_row_px=110, approach_timeout_s=14, stop_at_turn_position=True)
        follower = RoadFollower(config)
        far = {'pixel_transverse': {'row_px':96, 'kind':'far_opposite_tape'}}
        sequence = [inlet_at(), inlet_at(), {**inlet_at(), **far}, far]
        for index, frame in enumerate(sequence):
            stamp = index * 80_000_000
            decision = follower.update({'received_ns':stamp}, frame, stamp)
        self.assertEqual(decision['state'], 'APPROACH')
        deadline = decision['state_deadline_ns']
        stamp += 80_000_000
        decision = follower.update({'received_ns':stamp}, inlet_at(), stamp)
        self.assertEqual(decision['approach_structure'], 'connected_inlet_arms')
        self.assertEqual(decision['entry_confirm_frames'], 0)
        self.assertEqual(decision['state_deadline_ns'], deadline)
        stamp += 80_000_000
        decision = follower.update({'received_ns':stamp}, inlet_at(sides=('left',)), stamp)
        self.assertEqual(decision['state'], 'APPROACH_JUNCTION_EVIDENCE_LOST')

    def test_paired_paper_motion_only_refreshes_progress_with_current_road_evidence(self):
        config = replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1', 'west', 'left'),
                         junction_enter_row_px=110, approach_timeout_s=14, stop_at_turn_position=True)
        follower = RoadFollower(config)
        far = {'pixel_transverse': {'row_px':96, 'kind':'far_opposite_tape'}}
        sequence = [inlet_at(), inlet_at(), {**inlet_at(), **far},
                    {**far, 'approach_paper_bottoms_px':(138, 138)}]
        for index, frame in enumerate(sequence):
            stamp = index * 80_000_000
            decision = follower.update({'received_ns':stamp}, frame, stamp)
        deadline = decision['state_deadline_ns']
        for ms, pair in ((1000, (149, 138)), (1100, (145, 145))):
            stamp = ms * 1_000_000
            decision = follower.update({'received_ns':stamp}, {**far, 'approach_paper_bottoms_px':pair}, stamp)
            self.assertEqual(decision['state_deadline_ns'], deadline)
        stamp = 1_200_000_000
        observed = {**far, 'approach_paper_bottoms_px':(145, 146)}
        decision = follower.update({'received_ns':stamp}, observed, stamp)
        self.assertEqual(decision['state_deadline_ns'], 5_200_000_000)
        self.assertEqual(decision['entry_confirm_frames'], 0)
        stamp += 100_000_000
        decision = follower.update({'received_ns':stamp}, {'approach_paper_bottoms_px':(155, 155)}, stamp)
        self.assertEqual(decision['state'], 'APPROACH_JUNCTION_EVIDENCE_LOST')

    def test_approach_cruise_needs_current_centered_double_edges_and_a_strong_far_edge(self):
        config = replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1', 'west', 'left'),
                         approach_cruise_m_s=.018, approach_timeout_s=14, stop_at_turn_position=True)
        follower = RoadFollower(config)
        far = {'pixel_transverse': {'row_px':94, 'kind':'far_opposite_tape'}}
        short = {'image_plane': {'source':'short_border_pair','row':124,'center_x_px':162.4}}
        soft = {'pixel_transverse': {'row_px':94, 'kind':'far_opposite_trace'}}
        samples = [(inlet_at(), .02), (inlet_at(), .02), ({**short, **far}, .02),
                   ({**short, **far}, .018), ({**short, **soft}, .012), (far, .012),
                   ({**short, 'pixel_transverse': {'row_px':103, 'kind':'far_opposite_tape'}}, .012)]
        for index, (sample, speed) in enumerate(samples):
            stamp = index * 80_000_000
            decision = follower.update({'received_ns':stamp}, sample, stamp)
            self.assertEqual(decision['proposal_si'], (speed, 0., 0.))
        stamp += 80_000_000
        stopped = follower.update({'received_ns':stamp}, {}, stamp)
        self.assertEqual(stopped['state'], 'APPROACH_JUNCTION_EVIDENCE_LOST')

    def test_west_inlet_requires_structure_and_current_approach_evidence(self):
        config = replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1','west','left'), junction_enter_row_px=110)
        full = turn_position_at(110)
        for inlet, approach_scene, outcome in (
                (vision_at(162.), None, 'JUNCTION_STRUCTURE_UNCONFIRMED'),
                (inlet_at(), vision_at(162.), 'APPROACH_JUNCTION_EVIDENCE_LOST')):
            with self.subTest(outcome=outcome):
                follower = RoadFollower(config)
                sequence = [inlet, inlet, approach_scene if outcome == 'OUTLET_STRUCTURE_UNCONFIRMED' else full]
                if approach_scene:
                    sequence.extend([approach_scene, approach_scene])
                for i, observed in enumerate(sequence):
                    stamp = i*38_000_000
                    decision = follower.update({'received_ns':stamp}, observed, stamp)
                self.assertEqual(decision['state'], outcome)
                self.assertIsNone(decision['command_source'])

    def test_extended_west_approach_progress_does_not_prove_turn_position(self):
        config = replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1', 'west', 'left'),
                         junction_enter_row_px=110, approach_timeout_s=14, stop_at_turn_position=True)
        follower = RoadFollower(config)

        def evaluate(ms, row=None, kind='far_opposite_tape', received_ms=None):
            observed = inlet_at() if row is None or ms == 60 else {}
            if row is not None:
                observed['pixel_transverse'] = {'row_px':row, 'kind':kind}
                if kind == 'transverse_tape_candidate':
                    observed['junction_visual'] = turn_position_at(row)['junction_visual']
            received = ms if received_ms is None else received_ms
            return follower.update({'received_ns':received * 1_000_000}, observed, ms * 1_000_000)

        evaluate(0)
        evaluate(35)
        evaluate(60, 94)
        entry = evaluate(110, 94)
        self.assertEqual(entry['state'], 'APPROACH')
        self.assertEqual(entry['state_deadline_ns'], 4_110_000_000)
        evaluate(1400, 94)
        self.assertEqual(evaluate(1490, 96, 'far_opposite_trace')['state_deadline_ns'], 4_110_000_000)
        self.assertEqual(evaluate(1540, 96)['state_deadline_ns'], 4_110_000_000)
        self.assertEqual(evaluate(1541, 96, received_ms=1540)['state_deadline_ns'], 4_110_000_000)
        advanced = evaluate(1590, 96)
        self.assertEqual(advanced['approach_progress_row_px'], 96)
        self.assertEqual(advanced['state_deadline_ns'], 5_590_000_000)
        evaluate(4750, 109)
        self.assertEqual(evaluate(4800, 110, 'transverse_tape_candidate')['state'], 'APPROACH')
        stopped = evaluate(4850, 111, 'transverse_tape_candidate')
        self.assertEqual(stopped['state'], 'APPROACH')
        self.assertEqual(stopped['entry_confirm_frames'], 0)
        self.assertFalse(stopped['junction_history']['ready_to_turn'])

    def test_extended_west_approach_stops_on_stalled_progress_and_at_absolute_cap(self):
        config = replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1', 'west', 'left'),
                         junction_enter_row_px=110, approach_timeout_s=14, stop_at_turn_position=True)
        for progressing, reason in ((False, 'APPROACH_VISUAL_PROGRESS_TIMEOUT'), (True, 'APPROACH_TIMEOUT')):
            with self.subTest(progressing=progressing):
                follower = RoadFollower(config)
                samples = [(0, None), (35, None), (60, 94), (110, 94)]
                if progressing:
                    for time, row in ((1010, 96), (4160, 98), (7360, 100), (10360, 102), (13410, 104)):
                        samples.extend([(time - 50, row), (time, row)])
                    samples.extend([(14109, 104), (14110, 104)])
                else:
                    samples.extend([(3000, 96), (3060, 94), (4109, 94), (4110, 94)])
                for time, row in samples:
                    stamp = time * 1_000_000
                    vision = inlet_at() if row is None or time == 60 else {}
                    if row is not None:
                        vision['pixel_transverse'] = {'row_px':row, 'kind':'far_opposite_tape'}
                    decision = follower.update({'received_ns':stamp}, vision, stamp)
                self.assertEqual(decision['state'], reason)
                self.assertEqual(decision['proposal_si'], (0., 0., 0.))

    def test_opposite_short_border_segments_support_only_the_inlet(self):
        gray = np.full((240, 320), 140, dtype=np.uint8)
        gray[122:134, :30] = 45
        gray[120:128, 293:] = 45
        pair = search_short_border_pair(gray, 124)
        self.assertEqual(pair['source'], 'short_border_pair')
        self.assertEqual(pair['shared_rows'], 6)
        gray[:, 290:] = 140
        self.assertIsNone(search_short_border_pair(gray, 124))
        gray[122:126, :] = 45
        self.assertIsNone(search_short_border_pair(gray, 124))
        config = replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1', 'west', 'left'))
        follower = RoadFollower(config)
        self.assertEqual(follower.update({'received_ns':0}, {'image_plane':pair}, 0)['state'],
                         'START_BEFORE_JUNCTION_REQUIRED')
        follower = RoadFollower(config)
        follower.update({'received_ns':0}, inlet_at(), 0)
        decision = follower.update({'received_ns':50_000_000}, {'image_plane':pair}, 50_000_000)
        self.assertEqual(decision['state'], 'TRACK')
        self.assertFalse(decision['outlet_dual_tape_supported'])

    def _turn_fixture(self, action='left', config=None):
        follower = RoadFollower(config or replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1', 'west', action)))
        for index, observed in enumerate(observed_exit_sequence()):
            stamp = index * 10_000_000
            decision = follower.update({'received_ns':stamp, 'frame_id':index}, observed, stamp)
        self.assertEqual(decision['state'], 'TURN')
        return follower

    def test_west_rows_and_elapsed_approach_are_not_turn_position(self):
        config = replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1', 'west', 'left'), junction_enter_row_px=110)
        follower = RoadFollower(config)
        sequence = [inlet_at(), inlet_at()] + [{'pixel_transverse': {'row_px':145}}] * 6
        for index, observed in enumerate(sequence):
            stamp = index * 80_000_000
            decision = follower.update({'received_ns':stamp}, observed, stamp)
        self.assertEqual(decision['state'], 'APPROACH')
        self.assertEqual(decision['entry_confirm_frames'], 0)
        self.assertEqual(decision['turn_position'], {})

    def test_single_connected_corner_cannot_confirm_west_turn(self):
        config = replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1', 'west', 'left'))
        follower = RoadFollower(config)
        for index, observed in enumerate([inlet_at(sides=('left',))] * 2 + [turn_position_at()] * 4):
            stamp = index * 50_000_000
            decision = follower.update({'received_ns':stamp}, observed, stamp)
        self.assertEqual(decision['state'], 'APPROACH')
        self.assertEqual(decision['entry_confirm_frames'], 0)

    def test_position_geometry_can_start_approach_without_a_transverse_row(self):
        follower = RoadFollower(replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1', 'west', 'left')))
        for index, observed in enumerate(observed_exit_sequence()):
            observed.pop('pixel_transverse', None)
            stamp = index * 10_000_000
            decision = follower.update({'received_ns':stamp}, observed, stamp)
        self.assertEqual(decision['state'], 'TURN')

    def test_open_ground_after_corners_disappear_does_not_prove_arrival(self):
        follower = RoadFollower(replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1', 'west', 'left')))
        open_scene = turn_position_at()
        open_scene['junction_visual']['position'].update(near_corners=False, mode='open_crossroad_after_inlet')
        for index, observed in enumerate([inlet_at()] * 2 + [open_scene] * 4):
            stamp = index * 50_000_000
            decision = follower.update({'received_ns':stamp}, observed, stamp)
        self.assertEqual(decision['state'], 'APPROACH')
        self.assertEqual(decision['entry_confirm_frames'], 0)
        self.assertFalse(decision['near_corners_confirmed'])

    def test_history_retains_structure_but_snapshots_cannot_authorize_motion(self):
        for action in ('left', 'right'):
            history = JunctionHistory(DEFAULT_ROAD_CONFIG)
            for index, observed in enumerate((history_scene(94, structure=True), history_scene(95, structure=True))):
                history.update({'received_ns':index*40_000_000, 'frame_id':index}, observed['junction_visual'], action)
            snapshot = history.snapshot()
            positive = JunctionHistory.from_snapshot(DEFAULT_ROAD_CONFIG, snapshot).assess(history_scene(None)['junction_visual'], action)
            negative = JunctionHistory.from_snapshot(DEFAULT_ROAD_CONFIG, snapshot).assess(history_scene(120)['junction_visual'], action)
            self.assertTrue(positive['candidate'])
            self.assertFalse(negative['candidate'])
            self.assertTrue(positive['diagnostic_only'])
            self.assertFalse(positive['motion_eligible'])
            self.assertFalse(positive['ready_to_turn'])
            cold = JunctionHistory(DEFAULT_ROAD_CONFIG).assess(history_scene(None)['junction_visual'], action)
            self.assertFalse(cold['candidate'])
            blocked = history_scene(None, left_open=0. if action == 'left' else .95,
                                    right_open=0. if action == 'right' else .95)['junction_visual']
            self.assertFalse(JunctionHistory.from_snapshot(DEFAULT_ROAD_CONFIG, snapshot).assess(blocked, action)['candidate'])
        # The optional visible-edge reference is explicit fixture data. A left
        # field label cannot authorize the right direction or a cold snapshot.
        checkpoint = {'reference_id':'SOFTWARE_FIXTURE_ONLY', 'source_hashes':['0'*64],
                      'row_min_px':198., 'row_max_px':210., 'min_span_px':300.,
                      'slope_min':-.02, 'slope_max':.02, 'verified_left':True, 'verified_right':False}
        config = replace(DEFAULT_ROAD_CONFIG, junction_visible_checkpoint=checkpoint)
        for action in ('left', 'right'):
            history = JunctionHistory(config)
            sequence = [history_scene(94, structure=True), history_scene(95, structure=True)]
            sequence += [history_scene(row) for row in (115, 135, 155, 175, 195, 202, 205)]
            for index, observed in enumerate(sequence):
                decision = history.update({'received_ns':index*40_000_000, 'frame_id':index}, observed['junction_visual'], action)
            self.assertEqual(decision['ready_to_turn'], action == 'left')
            self.assertEqual(decision['ready_source'], 'verified_visible_boundary_checkpoint' if action == 'left' else None)
            # A substantial inter-frame gap cancels eligibility even while the
            # same reference appearance remains visible.
            lost = history.update({'received_ns':1_000_000_000, 'frame_id':99}, history_scene(205)['junction_visual'], action)
            self.assertFalse(lost['ready_to_turn'])
            self.assertFalse(lost['motion_eligible'])

    def test_shared_reacquire_needs_direction_loss_and_consecutive_fresh_double_lines(self):
        for action in ('left', 'right'):
            with self.subTest(action=action), patch('V10_REAL.road_follow.visual_motion', side_effect=fixture_motion):
                follower = self._turn_fixture(action)
                def evaluate(ms, observed, frame_id=None):
                    stamp = ms * 1_000_000
                    return follower.update({'received_ns':stamp, 'frame_id':ms if frame_id is None else frame_id}, observed, stamp)
                # Old entrance, one line and insufficient flow cannot complete a turn.
                old = evaluate(250, outlet_at(direction=action.upper(), inlet_like=True))
                self.assertEqual(old['state'], 'TURN')
                single = evaluate(300, outlet_at(direction=action.upper(), dual=False))
                self.assertEqual(single['state'], 'TURN')
                first = evaluate(350, outlet_at(direction=action.upper()))
                self.assertEqual(first['state'], 'REACQUIRE')
                self.assertEqual(first['reacquired_frames'], 1)
                duplicate = evaluate(380, outlet_at(direction=action.upper()), frame_id=350)
                self.assertEqual(duplicate['reacquired_frames'], 1)
                self.assertFalse(duplicate['junction_complete'])
                self.assertEqual(evaluate(400, outlet_at(direction=action.upper()))['reacquired_frames'], 2)
                complete = evaluate(450, outlet_at(direction=action.upper()))
                self.assertEqual(complete['state'], 'TRACK')
                self.assertTrue(complete['junction_complete'])

    def test_reverse_visual_motion_resets_turn_evidence(self):
        with patch('V10_REAL.road_follow.visual_motion', side_effect=fixture_motion):
            follower = self._turn_fixture('left')
            for ms, direction in ((250, 'LEFT'), (300, 'RIGHT'), (350, 'LEFT')):
                stamp = ms * 1_000_000
                decision = follower.update({'received_ns':stamp}, outlet_at(direction=direction), stamp)
            self.assertEqual(decision['state'], 'TURN')
            self.assertEqual(decision['turn_motion_frames'], 1)
            self.assertFalse(decision['turn_direction_confirmed'])

    def test_original_inlet_reappearing_after_correct_flow_is_not_an_outlet(self):
        with patch('V10_REAL.road_follow.visual_motion', side_effect=fixture_motion), patch(
                'V10_REAL.road_follow.inlet_scene_match', return_value={'matched': True, 'match_count': 12,
                    'coherent_fraction': 1., 'median_shift_px': 0.}):
            follower = self._turn_fixture('left')
            follower.inlet_visual_anchors.append({'motion_features': {'points': [[80, 110]] * 12}})
            for ms, observed in ((250, outlet_at(dual=False)), (300, outlet_at()), (350, outlet_at())):
                stamp = ms * 1_000_000
                decision = follower.update({'received_ns':stamp}, observed, stamp)
            self.assertTrue(decision['turn_direction_confirmed'])
            self.assertTrue(decision['inlet_scene_revisited'])
            self.assertEqual(decision['state'], 'TURN')
            self.assertFalse(decision['junction_complete'])

    def test_turn_delay_never_substitutes_for_visual_direction(self):
        with patch('V10_REAL.road_follow.visual_motion', side_effect=fixture_motion):
            follower = self._turn_fixture('left')
            stamp = 8_000_000_000
            decision = follower.update({'received_ns':stamp}, outlet_at(direction=None), stamp)
            self.assertEqual(decision['state'], 'TURN')
            self.assertFalse(decision['turn_direction_confirmed'])
            stamp = 15_200_000_000
            self.assertEqual(follower.update({'received_ns':stamp}, outlet_at(), stamp)['state'], 'TURN_TIMEOUT')

    def test_reacquire_rejects_discontinuous_pair(self):
        with patch('V10_REAL.road_follow.visual_motion', side_effect=fixture_motion):
            follower = self._turn_fixture('left')
            for ms, observed in ((250, outlet_at(dual=False)), (300, outlet_at()), (350, outlet_at(width=70.))):
                stamp = ms * 1_000_000
                decision = follower.update({'received_ns':stamp}, observed, stamp)
            self.assertEqual(decision['state'], 'OUTLET_NOT_VISIBLE')
            self.assertEqual(decision['proposal_si'], (0., 0., 0.))

    def test_reacquire_requires_an_unbroken_fresh_frame_sequence(self):
        with patch('V10_REAL.road_follow.visual_motion', side_effect=fixture_motion):
            follower = self._turn_fixture('left')
            for ms, observed in ((250, outlet_at(dual=False)), (300, outlet_at()), (450, outlet_at())):
                stamp = ms * 1_000_000
                decision = follower.update({'received_ns':stamp}, observed, stamp)
            self.assertEqual(decision['state'], 'REACQUIRE_FRAME_GAP')
            self.assertEqual(decision['proposal_si'], (0., 0., 0.))

    def test_stationary_hello_clears_a_torn_line_and_reconnect_needs_fresh_grant(self):
        clock = LoopbackClock()
        link = Loopback(clock)
        link.decoder.feed(b'PARTIAL')
        with XYZCar('mock', transport=link) as car:
            car.stop()
            self.assertEqual(link.drive.history[-1], ('stop',))
        with tempfile.TemporaryDirectory() as folder, offline_rig(Path(folder),
                road_vision=lambda *_, **__: (None, vision_at(162.), {})) as (client, first_link):
            until(lambda: client.status()['wheels'])
            client.call('road-follow-start')
            until(lambda: acknowledgements(client, 'drive_acknowledged'))
            client.call('stop')
            until(lambda: acknowledgements(client, 'stop_acknowledged'))
            new_link = Loopback(first_link.clock)
            new_link.receiver = type(first_link.receiver)(new_link.drive, lambda a, b: a-b)
            with patch('lab_service.XYZCar', side_effect=lambda port, **options: XYZCar(port, transport=new_link, **options)):
                client.call('usb-connect', site_confirmed=True, xyz=True)
                until(lambda: client.status()['usb']['phase'] == 'connected')
                self.assertIsNone(client.status()['motion']['scope'])
                with self.assertRaises(ValueError):
                    client.call('road-follow-start')
                self.assertTrue(all(row == ('stop',) for row in new_link.drive.history))

    def test_short_serial_timeout_is_configured_before_hello(self):
        clock = LoopbackClock()
        link = Loopback(clock)
        link.open = Mock()
        with patch('serial.Serial', return_value=link) as serial_open, patch('motion.sleep'):
            with XYZCar('mock', priority_stop=True) as car:
                car.stop()
                self.assertEqual(serial_open.call_args.kwargs['timeout'], .005)
                self.assertEqual(serial_open.call_args.kwargs['write_timeout'], .020)
                self.assertFalse(hasattr(link, 'timeout'))
                link.open.assert_called_once()

    def test_road_watch_stops_at_the_state_or_frame_deadline_and_clears_windows(self):
        for state_deadline, expected in ((150_000_000,'ROAD_STATE_DEADLINE'), (None,'VISION_NOT_FRESH')):
            with self.subTest(state_deadline=state_deadline):
                events = []
                motion = Authority(lambda _, event:events.append(event), road_frame_max_ns=200_000_000)
                motion.grant(Scope('fixture',ROAD_FOLLOW_PHASE,monotonic()+3,(.02,0,.1),(1,-1,-1),1,'fixture',
                                   ('navigation',)))
                token = motion.claim('navigation')
                generation = motion.snapshot()['generation']
                frame = {'source':'car_wifi','stream':'mock','frame_id':1,'received_ns':1_000_000}
                decision = {'state':'TURN','command_source':'bounded_link','state_deadline_ns':state_deadline}
                with patch('motion.monotonic_ns',return_value=1_000_000):
                    motion.command(token,(.004,0,.06),1,visual_frame=frame,road_decision=decision)
                    self.assertTrue(motion.road_dispatch(motion.snapshot()['pending']))
                    motion.road_written(generation)
                    motion.road_acknowledged(generation)
                deadline = state_deadline or 201_000_000
                with patch('motion.monotonic_ns',return_value=deadline-1):
                    self.assertFalse(motion.road_io_cancelled(generation))
                with patch('motion.monotonic_ns',return_value=deadline):
                    self.assertTrue(motion.road_io_cancelled(generation))
                self.assertIsNone(motion.road_inflight)
                self.assertIsNone(motion.road_wire)
                self.assertIsNone(motion.snapshot()['scope'])
                self.assertEqual(events[-1]['reason'],expected)
                self.assertEqual(events[-1]['road_state'],'TURN')

    def test_left_right_center_and_original_clock(self):
        meta = {'received_ns':10}
        for center, comparison in ((140,self.assertGreater), (185,self.assertLess), (162,self.assertEqual)):
            decision = propose(meta, vision_at(center), 100_000_010)
            self.assertEqual(decision['state'], 'TRACK')
            vx, vy, yaw = decision['proposal_si']
            self.assertGreater(vx, 0)
            self.assertEqual(vy, 0)
            comparison(yaw, 0)
        for now in (9, 100_000_011):
            self.assertEqual(propose(meta, vision_at(162), now)['state'], 'STALE_FRAME')
        for vision, expected in ((vision_at(None), 'ROAD_SUPPORT_MISSING'), ({'error':'bad JPEG'}, 'DECODE_FAILED'),
                                 ({**vision_at(162), 'pixel_transverse': {'row_px': 122}}, 'NON_STRAIGHT_SCENE')):
            result = propose(meta, vision, 11)
            self.assertEqual(result['state'], expected)
            self.assertEqual(result['proposal_si'], (0.,0.,0.))

    def test_uses_supported_neighboring_rows_without_reusing_frames(self):
        meta = {'received_ns':0}
        observed = {'ibvs_features': {'samples':[{'row':120, 'center':153.}]},
                    'image_plane': {'center_x_px':152., 'row':122}}
        decision = propose(meta, observed, 10)
        self.assertEqual(decision['sample_row_px'], 120)
        self.assertGreater(decision['proposal_si'][2], 0.)
        observed['ibvs_features']['samples'] = []
        self.assertEqual(propose(meta, observed, 10)['sample_row_px'], 122)
        observed['ibvs_features']['reason'] = 'INCONSISTENT_TAPE'
        self.assertEqual(propose(meta, observed, 10)['state'], 'ROAD_SUPPORT_MISSING')

    def test_local_new_frame_steers_both_ways_one_bounded_action(self):
        center = 140.
        with tempfile.TemporaryDirectory() as folder, offline_rig(Path(folder),
                road_vision=lambda *_, **__: (None, vision_at(center), {})) as (client, serial):
            with self.assertRaises(ValueError):
                client.call('claim', owner='navigation')
            until(lambda: client.status()['wheels'])
            client.call('road-follow-start')
            first = until(lambda: acknowledgements(client, 'drive_acknowledged'))[0]
            center = 185.
            until(lambda: any(row['si'][2] < 0 for row in acknowledgements(client, 'drive_acknowledged')))
            stop = until(lambda: acknowledgements(client, 'stop_acknowledged'))[-1]
            drives = acknowledgements(client, 'drive_acknowledged')
            self.assertGreater(first['si'][2], 0)
            self.assertLess(first['vendor_lr_fb_turn'][2], 0)
            self.assertEqual(len({row['visual_frame_id'] for row in drives}), len(drives))
            self.assertTrue(all(row['si'][0] > 0 and row['si'][1] == 0 and row['wire_ttl_ms'] <= 240 for row in drives))
            self.assertEqual({row['request_id'] for row in drives}, {stop['request_id']})
            self.assertIn(stop['reason'], ('ACTION_DEADLINE','ACTION_EXPIRED'))
            self.assertEqual(serial.drive.history[-1], ('stop',))
            self.assertIsNone(client.status()['motion']['scope'])
            with self.assertRaises(ValueError):
                client.call('road-follow-start')

    def test_one_service_request_covers_the_inlet_turn_and_outlet(self):
        config = replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1','west','left'),
                         junction_enter_row_px=110, turn_search_after_s=.20, turn_timeout_s=.80, exit_follow_s=.25)
        shown = inlet_at()
        with patch('V10_REAL.road_follow.visual_motion', side_effect=fixture_motion), tempfile.TemporaryDirectory() as folder, offline_rig(Path(folder),
                road_vision=lambda *_, **__: (None, shown, {}), road_config=config,
                road_action_seconds=2.) as (client, serial):
            until(lambda: client.status()['wheels'])
            permit = client.call('road-follow-start')
            self.assertTrue(permit['trial_id'])

            def drives():
                return acknowledgements(client, 'drive_acknowledged')

            until(lambda: len(drives()) >= 2 and drives()[-1]['road_state']=='TRACK')
            shown = history_scene(94, structure=True, center=162.)
            until(lambda: drives()[-1]['road_state']=='APPROACH')
            for row in (114, 134, 154, 174, 194, 202):
                shown = history_scene(row)
                until(lambda: client.lab.road_follow_arm['follower'].junction_history.boundary['last_row_px'] == row)
            shown = history_scene(None)
            until(lambda: drives()[-1]['road_state']=='TURN')
            shown = outlet_at(163.)
            stop = until(lambda: acknowledgements(client, 'stop_acknowledged'))[-1]
            sent = drives()
            progression = [row['road_state'] for index, row in enumerate(sent)
                           if not index or row['road_state'] != sent[index-1]['road_state']]
            self.assertEqual(progression, ['TRACK','APPROACH','TURN','REACQUIRE','TRACK'])
            self.assertEqual({row['request_id'] for row in sent}, {stop['request_id']})
            self.assertEqual(len({row['visual_frame_id'] for row in sent}), len(sent))
            self.assertIn(stop['reason'], ('ROAD_STATE_DEADLINE','EXIT_TRACK_LIMIT'))
            self.assertEqual(serial.drive.history[-1], ('stop',))

    def test_service_stops_at_candidate_position_without_any_turn(self):
        config = replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1','west','left'),
                         junction_enter_row_px=110, stop_at_turn_position=True)
        shown = inlet_at()
        with tempfile.TemporaryDirectory() as folder, offline_rig(Path(folder),
                road_vision=lambda *_, **__: (None, shown, {}), road_config=config,
                road_action_seconds=2.) as (client, serial):
            until(lambda: client.status()['wheels'])
            client.call('road-follow-start')
            until(lambda: len(acknowledgements(client, 'drive_acknowledged')) >= 2)
            shown = history_scene(94, structure=True, center=162.)
            until(lambda: acknowledgements(client, 'drive_acknowledged')[-1]['road_state'] == 'APPROACH')
            for row in (114, 134, 154, 174, 194, 202):
                shown = history_scene(row)
                until(lambda: client.lab.road_follow_arm['follower'].junction_history.boundary['last_row_px'] == row)
            shown = history_scene(None)
            stop = until(lambda: acknowledgements(client, 'stop_acknowledged'))[-1]
            sent = acknowledgements(client, 'drive_acknowledged')
            self.assertEqual({row['road_state'] for row in sent}, {'TRACK', 'APPROACH'})
            self.assertTrue(all(row['si'][2]==0 for row in sent))
            self.assertEqual(stop['reason'], 'TURN_POSITION_REACHED')
            self.assertEqual(serial.drive.history[-1], ('stop',))
            self.assertIsNone(client.status()['motion']['scope'])

    def test_fresh_faults_stop_and_revoke(self):
        for expected in ('ROAD_SUPPORT_MISSING', 'DECODE_FAILED', 'VISION_NOT_FRESH', 'VIDEO_NOT_FRESH', 'OPERATOR_STOP', 'USB_FAULT'):
            with self.subTest(reason=expected), tempfile.TemporaryDirectory() as folder:
                frame = vision_at(162.)
                with offline_rig(Path(folder), road_vision=lambda *_, **__: (None, frame, {})) as (client, serial):
                    until(lambda: client.status()['wheels'])
                    client.call('road-follow-start')
                    until(lambda: acknowledgements(client, 'drive_acknowledged'))
                    if expected == 'ROAD_SUPPORT_MISSING':
                        frame = vision_at(None)
                    elif expected == 'DECODE_FAILED':
                        frame = {'error':'bad JPEG'}
                    elif expected == 'VISION_NOT_FRESH':
                        # Keep the source connected but prevent new received frames.
                        patcher = patch.object(client.lab, '_frame')
                        patcher.start()
                        self.addCleanup(patcher.stop)
                    elif expected == 'VIDEO_NOT_FRESH':
                        client.lab.stream_stop.set()
                    elif expected == 'USB_FAULT':
                        serial.drop_replies = True
                    else:
                        client.call('stop')
                    if expected == 'USB_FAULT':
                        until(lambda: client.status()['usb']['phase'] == 'fault')
                    else:
                        stop = until(lambda: acknowledgements(client, 'stop_acknowledged'))[-1]
                        self.assertEqual(stop['reason'], expected)
                    self.assertIsNone(client.status()['motion']['scope'])
                    self.assertEqual(serial.drive.history[-1], ('stop',))
                    with self.assertRaises(ValueError):
                        client.call('road-follow-start')

    def test_intermediate_stop_consumes_segment_before_expiry(self):
        with tempfile.TemporaryDirectory() as folder, offline_rig(Path(folder), road_pause_margin=True,
                road_vision=lambda *_, **__: (None, vision_at(162.), {})) as (client, serial):
            until(lambda: client.status()['wheels'])
            client.call('road-follow-start')
            until(lambda: acknowledgements(client, 'drive_acknowledged'))
            with patch.object(client.lab, '_frame'):
                stop = until(lambda: acknowledgements(client, 'stop_acknowledged'))[-1]
            self.assertEqual(stop['reason'], 'VISUAL_MARGIN_STOP')
            self.assertIsNone(client.status()['motion']['scope'])
            self.assertEqual(serial.drive.history[-1], ('stop',))
            with self.assertRaises(ValueError):
                client.call('road-follow-start')

    def test_lost_drive_ack_is_preempted_without_interleaving_status(self):
        with tempfile.TemporaryDirectory() as folder, offline_rig(Path(folder), road_pause_margin=True,
                road_vision=lambda *_, **__: (None, vision_at(162.), {})) as (client, serial):
            until(lambda: client.status()['wheels'])
            wire = []
            original = serial.write
            original_read = serial.read

            def write(data):
                wire.append(data.split()[0])
                length = original(data)
                if data.startswith(b'DRIVE_XY '):
                    serial.incoming.clear()
                return length

            def read(count):
                if not serial.incoming:
                    sleep(.003)
                return original_read(count)

            with patch.object(serial,'write', side_effect=write), patch.object(serial,'read', side_effect=read):
                client.call('road-follow-start')
                stopped = until(lambda: acknowledgements(client, 'stop_acknowledged'))[-1]
            self.assertEqual(stopped['reason'], 'DRIVE_REPLY_DEADLINE')
            start = wire.index(b'DRIVE_XY')
            self.assertEqual(wire[start:start+2], [b'DRIVE_XY',b'STOP'])
            requested = acknowledgements(client,'stop_requested')[-1]
            self.assertLess(requested['host_monotonic_ns']-requested['visual_received_ns'],100_000_000)
            self.assertLess(stopped['wire_send_started_ns']-requested['host_monotonic_ns'],25_000_000)
            self.assertIsNone(client.status()['motion']['scope'])
