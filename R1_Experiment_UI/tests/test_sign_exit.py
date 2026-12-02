"""Generated-pixel and feature fixtures, not field completion evidence."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from V10_REAL.road_follow import DEFAULT_ROAD_CONFIG, JunctionRoute, RoadFollower, load_road_config, propose
from V10_REAL.sign_exit import SignExitHistory, observe_papers
from test_road_follow import history_scene, outlet_at, fixture_motion, vision_at


def pixels(top=None):
    image = np.full((240, 320, 3), (160, 145, 125), np.uint8)
    if top is not None:
        for left, right in ((30, 110), (210, 290)):
            image[top:min(top+36, 240), left:right] = (225, 240, 250)
    return image


def config():
    return replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1', 'west', 'left'),
                   turn_position_mode='sign_exit', frame_max_ms=200)


KNOWN = {'history_confirmed': True, 'confirmed_exits': ['left', 'right'], 'diagnostic_only': False}
OPEN = {'open_fraction': .95, 'left_open_fraction': .95, 'right_open_fraction': .95,
        'inlet_visible': False, 'pair_visible': False}
TOPS = (120, 135, 155, 175, 195, 210, 225)


class SignExitTest(unittest.TestCase):
    def observe_sequence(self, tops, *, known=KNOWN, opening=OPEN):
        tracker = SignExitHistory(config())
        outputs = []
        for index, top in enumerate(tops):
            outputs.append(tracker.update(
                {'received_ns': index*60_000_000, 'frame_id': index, 'stream': 'one', 'source': 'offline_fixture'},
                observe_papers(pixels(top)), known, opening, 'left'))
        return tracker, outputs

    def test_observed_bottom_exit_needs_two_new_absent_frames(self):
        _, results = self.observe_sequence((*TOPS, None, None))
        self.assertFalse(any(row['ready_to_turn'] for row in results[:-1]))
        self.assertTrue(results[-1]['ready_to_turn'])
        self.assertTrue(results[len(TOPS)-1]['near_exit_seen'])

    def test_one_paper_or_an_early_dropout_does_not_trigger(self):
        _, rows = self.observe_sequence((120, 135, 155, None, None))
        self.assertFalse(any(r['ready_to_turn'] for r in rows))
        image = pixels(225)
        image[:, 160:] = (160, 145, 125)
        self.assertIsNone(observe_papers(image)['boxes'])

    def test_cold_start_static_or_wrong_exit_history_cannot_trigger(self):
        for tops, known in (((None,)*5, KNOWN), ((225,)*5+(None, None), KNOWN),
                            ((*TOPS, None, None), {}),
                            ((*TOPS, None, None), {**KNOWN, 'confirmed_exits': ['right']}),
                            ((*TOPS, None, None), {**KNOWN, 'diagnostic_only': True})):
            with self.subTest(tops=tops, known=known):
                _, rows = self.observe_sequence(tops, known=known)
                self.assertFalse(any(r['ready_to_turn'] for r in rows))

    def test_closed_target_opening_cannot_trigger(self):
        _, rows = self.observe_sequence((*TOPS, None, None), opening={**OPEN, 'left_open_fraction': .2})
        self.assertFalse(rows[-1]['ready_to_turn'])

    def test_one_lingering_paper_does_not_count_as_both_exiting(self):
        tracker, _ = self.observe_sequence(TOPS)
        image = pixels(230)
        image[:, 160:] = (160, 145, 125)
        observation = observe_papers(image)
        self.assertIsNone(observation['boxes'])
        self.assertTrue(observation['remaining_candidates'])
        for i in range(3):
            result = tracker.update({'received_ns': (len(TOPS)+i)*60_000_000,
                                     'frame_id':100+i, 'stream':'one', 'source':'offline_fixture'},
                                    observation, KNOWN, OPEN, 'left')
            self.assertFalse(result['ready_to_turn'])
            self.assertEqual(result['confirmation_frames'], 0)

    def test_repeated_frame_stream_change_and_gap_do_not_supply_exit(self):
        for fault in ('repeated', 'stream', 'gap'):
            tracker, _ = self.observe_sequence((*TOPS, None))
            meta = {'received_ns': len(TOPS)*60_000_000, 'frame_id': len(TOPS),
                    'stream': 'one', 'source': 'offline_fixture'}
            if fault == 'stream':
                meta.update(stream='two', received_ns=meta['received_ns']+60_000_000, frame_id=99)
            if fault == 'gap':
                meta.update(received_ns=meta['received_ns']+500_000_000, frame_id=99)
            result = tracker.update(meta, observe_papers(pixels()), KNOWN, OPEN, 'left')
            self.assertFalse(result['ready_to_turn'], fault)

    def test_reverse_motion_and_identity_jump_cannot_trigger(self):
        for tops in ((120, 135, 155, 145, 225, None, None), (120, 135, 225, None, None)):
            _, rows = self.observe_sequence(tops)
            self.assertFalse(any(r['ready_to_turn'] for r in rows))

    def run_to_turn(self, action='left'):
        cfg = replace(config(), route=JunctionRoute('REAL_MAP_V1', 'west', action))
        follower = RoadFollower(cfg)
        outputs = []
        for i, top in enumerate((*TOPS, None, None)):
            frame = history_scene(92+i, structure=i < 3, center=162. if i < 2 else None)
            if i >= 3:
                frame = history_scene(None)
            frame['turn_papers'] = observe_papers(pixels(top))
            stamp = i*60_000_000
            outputs.append(follower.update({'received_ns': stamp, 'frame_id': i, 'stream': 'one',
                                            'source': 'offline_fixture'}, frame, stamp))
        return follower, outputs

    def test_shared_fsm_left_and_right_arc_then_existing_reacquire(self):
        for action, direction, sign in (('left', 'LEFT', 1), ('right', 'RIGHT', -1)):
            follower, rows = self.run_to_turn(action)
            self.assertEqual(rows[-1]['state'], 'TURN', rows)
            vx, vy, yaw = rows[-1]['proposal_si']
            self.assertGreater(vx, 0)
            self.assertEqual(vy, 0)
            self.assertGreater(sign*yaw, 0)
            states = []
            for i in range(5):
                stamp = (len(rows)+i)*60_000_000
                with patch('V10_REAL.road_follow.visual_motion', side_effect=fixture_motion):
                    result = follower.update({'received_ns': stamp, 'frame_id': 100+i,
                                               'stream': 'one', 'source': 'offline_fixture'},
                                              outlet_at(direction=direction), stamp)
                states.append(result['state'])
            self.assertIn('REACQUIRE', states)
            self.assertEqual(states[-1], 'TRACK')
            self.assertTrue(follower.junction_complete)

    def test_turn_requires_real_direction_and_dual_lines(self):
        for case in ('single', 'wrong_direction', 'inlet'):
            follower, rows = self.run_to_turn()
            for i in range(5):
                stamp = (len(rows)+i)*60_000_000
                frame = outlet_at(direction='RIGHT' if case == 'wrong_direction' else 'LEFT',
                                  dual=case != 'single', inlet_like=case == 'inlet')
                with patch('V10_REAL.road_follow.visual_motion', side_effect=fixture_motion):
                    follower.update({'received_ns': stamp, 'frame_id': 100+i}, frame, stamp)
            self.assertFalse(follower.junction_complete, case)

    def test_north_profile_keeps_route_and_restores_same_straight_proposal(self):
        cfg = load_road_config('configs/north_left_sign_exit.json')
        self.assertEqual(cfg.route.outlet, 'north')
        self.assertEqual(cfg.route.action, 'left')
        for center in (130., 160., 180., None):
            meta = {'received_ns': 0}
            original = propose(meta, vision_at(center), 0, DEFAULT_ROAD_CONFIG)
            candidate = propose(meta, vision_at(center), 0, cfg)
            self.assertEqual(candidate['proposal_si'], original['proposal_si'])


if __name__ == '__main__':
    unittest.main()
