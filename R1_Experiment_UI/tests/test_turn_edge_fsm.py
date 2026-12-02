"""Generated features exercise TURN edge feedback; no field images or transport."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from V10_REAL.road_follow import DEFAULT_ROAD_CONFIG, JunctionRoute, RoadFollower, load_road_config
from V10_REAL.sign_exit import observe_papers
from test_road_follow import fixture_motion, history_scene, outlet_at, vision_at
from test_sign_exit import pixels, TOPS


class TurnEdgeFSMTest(unittest.TestCase):
    def config(self, action='left'):
        return replace(load_road_config('configs/north_left_sign_exit.json'),
                       route=JunctionRoute('REAL_MAP_V1', 'west', action))

    def evaluate(self, follower, observed, *, identity=None, received_ns=None,
                 source='offline_fixture', stream='turn_edge_fsm'):
        """One generated frame; optical flow is an explicit software fixture."""
        last_stamp = follower.last_visual_capture_ns
        stamp = (0 if last_stamp is None else last_stamp+60_000_000) if received_ns is None else received_ns
        last_id = follower.last_visual_frame_id
        frame_id = (0 if last_id is None else last_id+1) if identity is None else identity
        meta = {'frame_id':frame_id, 'received_ns':stamp, 'capture_requested_ns':stamp,
                'source':source, 'stream':stream}
        with patch('V10_REAL.road_follow.visual_motion', side_effect=fixture_motion):
            return follower.update(meta, observed, stamp)

    def turn_fixture(self, action='left', horizons=(80.,)*3, clearances=None):
        """Use the existing sign-exit FSM path, including observed inlet/exit history."""
        follower = RoadFollower(self.config(action))
        for index,horizon in enumerate(horizons):
            sample = vision_at(follower.config.reference_x_px)
            sample['turn_edges'] = {'horizon_row_px':horizon}
            if clearances is not None:
                sample['turn_edges']['reference_clearance_px'] = clearances[index]
            self.assertEqual(self.evaluate(follower, sample)['state'], 'TRACK')
        for index, top in enumerate((*TOPS, None, None)):
            sample = (history_scene(92+index, structure=True, center=162. if index < 2 else None)
                      if index < 3 else history_scene(None))
            sample['turn_papers'] = observe_papers(pixels(top))
            decision = self.evaluate(follower, sample)
        self.assertEqual(decision['state'], 'TURN')
        self.assertTrue({'left', 'right'} <= follower.confirmed_arms)
        self.assertTrue(decision['selected_exit_confirmed'])
        return follower

    def prime_direction(self, follower):
        """Two fresh, coherent observations establish direction and entrance loss."""
        for _ in range(2):
            decision = self.evaluate(follower, outlet_at(direction=follower.config.route.action.upper(), dual=False))
        self.assertTrue(decision['turn_direction_confirmed'])
        self.assertTrue(follower.turn_inlet_lost)
        return decision

    def single_edge(self, follower, error=20., *, direction=None, inlet_visible=False):
        """A measured single tape supplies a vanishing direction, never a lane centre."""
        action = follower.config.route.action
        direction = action.upper() if direction is None else direction
        sign = 1 if action == 'left' else -1
        reference, horizon = follower.config.reference_x_px, 80.
        heading = reference-sign*error
        probe = reference-sign*50.
        slope = (probe-heading)/(follower.config.target_row_px-horizon)
        line = [[heading+slope*(row-horizon), row] for row in (110., 170.)]
        sample = outlet_at(direction=direction, dual=inlet_visible, inlet_like=inlet_visible)
        sample['turn_edges'] = {'image_width_px':320, 'image_height_px':240,
                                'candidates':[{'line':line, 'side':action, 'quality':1.}]}
        return sample

    def test_track_cache_uses_distinct_frames_and_only_track_measurements(self):
        follower = RoadFollower(self.config())
        sample = {**vision_at(162.4), 'turn_edges':{'horizon_row_px':80.,
                  'reference_clearance_px':{'left':40.,'right':-40.}}}
        self.evaluate(follower, sample)
        duplicate = self.evaluate(follower, sample, identity=0, received_ns=0)
        self.assertEqual(duplicate['state'], 'TRACK')
        self.assertEqual(list(follower.turn_horizon_rows), [80.])
        self.assertEqual(list(follower.turn_edge_clearances), [{'left':40.,'right':-40.}])
        for value in (None, float('nan'), float('inf'), True):
            self.evaluate(follower, {**vision_at(162.4), 'turn_edges':{'horizon_row_px':value}})
        self.assertEqual(list(follower.turn_horizon_rows), [80.])
        for _ in range(4):
            self.evaluate(follower, sample)
        self.assertEqual(len(follower.turn_horizon_rows), 5)
        follower = self.turn_fixture()
        cached = list(follower.turn_horizon_rows)
        single = self.single_edge(follower)
        single['turn_edges']['horizon_row_px'] = 120.
        self.evaluate(follower, single)
        self.assertEqual(list(follower.turn_horizon_rows), cached)

    def test_two_new_single_edges_adjust_yaw_for_both_turn_directions(self):
        yaws = {}
        for action, sign in (('left', 1), ('right', -1)):
            with self.subTest(action=action):
                follower = self.turn_fixture(action)
                bounded = self.prime_direction(follower)
                self.assertEqual(bounded['proposal_si'], (min(follower.config.forward_m_s,follower.config.turn_forward_m_s), 0.,
                                                          sign*follower.config.turn_yaw_rad_s))
                pending = self.evaluate(follower, self.single_edge(follower))
                self.assertEqual(pending['command_source'], 'bounded_link')
                self.assertEqual(pending['turn_edge_guidance']['confirmation_frames'], 1)
                guided = self.evaluate(follower, self.single_edge(follower))
                self.assertEqual(guided['state'], 'TURN')
                self.assertEqual(guided['command_source'], 'turn_visual')
                self.assertGreater(sign*guided['proposal_si'][2], 0.)
                self.assertAlmostEqual(guided['proposal_si'][2], guided['turn_edge_guidance']['yaw_rad_s'])
                self.assertEqual(guided['proposal_si'][:2], (guided['turn_edge_guidance']['forward_m_s'], 0.))
                self.assertGreaterEqual(guided['proposal_si'][0],min(follower.config.forward_m_s,follower.config.turn_forward_m_s))
                self.assertLessEqual(guided['proposal_si'][0],follower.config.turn_forward_m_s)
                self.assertFalse(guided['reacquire_ready'])
                self.assertFalse(guided['reacquire_visual']['dual_boundary'])
                self.assertIsNone(guided['target_x_px'])
                aligned = self.evaluate(follower, self.single_edge(follower, error=10.))
                self.assertLess(abs(aligned['proposal_si'][2]), abs(guided['proposal_si'][2]))
                self.assertEqual(aligned['command_source'], 'turn_visual')
                for _ in range(4):
                    aligned = self.evaluate(follower, self.single_edge(follower, error=10.))
                    self.assertEqual(aligned['state'], 'TURN')
                    self.assertEqual(aligned['reacquired_frames'], 0)
                    self.assertFalse(aligned['junction_complete'])
                yaws[action] = guided['proposal_si'][2]
        self.assertAlmostEqual(yaws['left'], -yaws['right'])

    def test_turn_edge_clearance_changes_steering_without_inventing_a_lane_center(self):
        for action, sign in (('left',1),('right',-1)):
            outputs = []
            for distance in (20.,60.):
                follower = self.turn_fixture(action)
                follower.turn_edge_clearances.extend([{'left':distance,'right':-distance}]*3)
                self.prime_direction(follower)
                for _ in range(4):
                    decision = self.evaluate(follower, self.single_edge(follower,error=0.))
                self.assertEqual(decision['command_source'], 'turn_visual')
                self.assertTrue(decision['turn_edge_guidance']['lateral_valid'])
                self.assertIsNone(decision['target_x_px'])
                self.assertEqual(decision['proposal_si'][:2], (decision['turn_edge_guidance']['forward_m_s'],0.))
                self.assertLessEqual(abs(decision['proposal_si'][2]),follower.config.turn_yaw_rad_s)
                outputs.append(sign*decision['proposal_si'][2])
            self.assertGreater(outputs[0],outputs[1])

    def test_small_visual_countersteer_subtracts_motion_instead_of_resetting_route_evidence(self):
        follower = self.turn_fixture()
        follower.turn_edge_clearances.extend([{'left':60.,'right':-60.}]*3)
        for _ in range(12):
            self.evaluate(follower, outlet_at(direction='LEFT',dual=False))
        for _ in range(4):
            guided = self.evaluate(follower,self.single_edge(follower,error=0.))
        self.assertEqual(guided['command_source'],'turn_visual')
        self.assertLess(guided['proposal_si'][2],0.)
        previous = follower.turn_motion_shift_px
        corrected = self.evaluate(follower,self.single_edge(follower,error=0.,direction='RIGHT'))
        self.assertTrue(corrected['turn_direction_confirmed'])
        self.assertGreater(follower.turn_motion_shift_px,0.)
        self.assertLess(follower.turn_motion_shift_px,previous)
        self.assertEqual(corrected['command_source'],'turn_visual')

    def test_missing_or_unstable_track_horizon_cannot_supply_single_edge_feedback(self):
        for horizons in ((), (80.,), (80.,89.), (40., 60., 80., 100., 120.)):
            with self.subTest(horizons=horizons):
                follower = self.turn_fixture(horizons=horizons)
                self.prime_direction(follower)
                for _ in range(3):
                    decision = self.evaluate(follower, self.single_edge(follower))
                    self.assertEqual(decision['command_source'], 'bounded_link')
                    self.assertFalse(decision['turn_edge_guidance']['valid'])
                    self.assertEqual(decision['turn_edge_guidance']['reason'], 'CONFIRMED_HORIZON_REQUIRED')

    def test_two_distinct_consistent_inlet_references_can_enable_turn_feedback(self):
        for second,stable in (({'left':41.,'right':-41.},True),
                              ({'left':49.,'right':-41.},False),
                              ({'left':41.,'right':-49.},False)):
            with self.subTest(second_reference=second):
                follower = self.turn_fixture(horizons=(80.,81.),
                                             clearances=({'left':40.,'right':-40.},second))
                self.assertEqual(list(follower.turn_horizon_rows), [80.,81.])
                self.assertEqual(len(follower.turn_edge_clearances),2)
                self.prime_direction(follower)
                self.evaluate(follower,self.single_edge(follower,error=0.))
                guided = self.evaluate(follower,self.single_edge(follower,error=0.))
                self.assertEqual(guided['command_source'],'turn_visual')
                self.assertTrue(guided['turn_edge_guidance']['valid'])
                self.assertEqual(guided['turn_edge_guidance']['lateral_valid'],stable)
                self.assertEqual(guided['proposal_si'][0],guided['turn_edge_guidance']['forward_m_s'])
                if not stable:
                    self.assertIsNone(guided['turn_reference']['reference_clearance_px'])
                    self.assertEqual(guided['turn_edge_guidance']['offset_yaw_rad_s'],0.)
                    self.assertLessEqual(guided['proposal_si'][0],follower.config.turn_forward_m_s)
                self.assertFalse(guided['junction_complete'])

    def test_turn_gain_is_independent_while_none_keeps_shared_gain_compatibility(self):
        profile = self.config()
        self.assertEqual(profile.gain_rad_s_per_px, .007)
        self.assertIsNone(DEFAULT_ROAD_CONFIG.turn_gain_rad_s_per_px)
        for gain, expected in ((profile.turn_gain_rad_s_per_px, 20*.007*2/3), (None, 20*.007)):
            with self.subTest(turn_gain=gain), \
                    patch.object(self, 'config', return_value=replace(profile, turn_gain_rad_s_per_px=gain)):
                follower = self.turn_fixture()
            self.prime_direction(follower)
            sample = self.single_edge(follower, error=20.)
            # A vertical tape is exactly 20px from the reference in the new
            # unit-normal representation, isolating gain from line orientation.
            x = follower.config.reference_x_px-20.
            sample['turn_edges']['candidates'][0]['line'] = [[x,110.],[x,170.]]
            self.evaluate(follower, sample)
            decision = self.evaluate(follower, sample)
            self.assertEqual(decision['command_source'], 'turn_visual')
            self.assertAlmostEqual(decision['proposal_si'][2], expected)

    def test_cold_single_edges_cannot_create_junction_or_turn_history(self):
        for action in ('left', 'right'):
            with self.subTest(action=action):
                follower = RoadFollower(self.config(action))
                for _ in range(3):
                    decision = self.evaluate(follower, self.single_edge(follower))
                    self.assertNotEqual(decision['command_source'], 'turn_visual')
                    self.assertNotIn(decision['state'], ('TURN', 'REACQUIRE'))
                    self.assertFalse(follower.junction_complete)

    def test_wrong_or_missing_motion_history_cannot_enable_edge_feedback(self):
        for action in ('left', 'right'):
            for direction in ('NONE', 'RIGHT' if action == 'left' else 'LEFT'):
                with self.subTest(action=action, direction=direction):
                    follower = self.turn_fixture(action)
                    for _ in range(4):
                        decision = self.evaluate(follower, self.single_edge(follower, direction=direction))
                        self.assertFalse(decision['turn_direction_confirmed'])
                        self.assertEqual(decision['command_source'], 'bounded_link')
                        self.assertFalse(decision['turn_edge_guidance']['valid'])

    def test_visible_or_revisited_entrance_cannot_use_target_edge_feedback(self):
        follower = self.turn_fixture()
        # Isolate this TURN guard: the sign-exit fixture itself already observes
        # entrance loss before TURN, so restore the not-yet-lost precondition.
        follower.turn_inlet_lost = False
        # Entrance pair still present, even though a candidate target tape also exists.
        for _ in range(4):
            decision = self.evaluate(follower, self.single_edge(follower, inlet_visible=True))
        self.assertTrue(decision['turn_direction_confirmed'])
        self.assertFalse(follower.turn_inlet_lost)
        self.assertEqual(decision['command_source'], 'bounded_link')
        follower = self.turn_fixture()
        self.prime_direction(follower)
        follower.inlet_visual_anchors.append({'fixture':'observed_original_entrance'})
        with patch('V10_REAL.road_follow.inlet_scene_match', return_value={'matched':True}):
            for _ in range(3):
                decision = self.evaluate(follower, self.single_edge(follower))
                self.assertTrue(decision['inlet_scene_revisited'])
                self.assertEqual(decision['command_source'], 'bounded_link')
                self.assertFalse(decision['turn_edge_guidance']['valid'])

    def test_repeated_frame_identity_or_stamp_never_counts_as_new_edge_evidence(self):
        for repeated in ('identity', 'stamp'):
            with self.subTest(repeated=repeated):
                follower = self.turn_fixture()
                self.prime_direction(follower)
                pending = self.evaluate(follower, self.single_edge(follower))
                self.assertEqual(pending['turn_edge_guidance']['confirmation_frames'], 1)
                keyword = ({'identity':follower.last_visual_frame_id} if repeated == 'identity' else
                           {'received_ns':follower.last_visual_capture_ns})
                duplicate = self.evaluate(follower, self.single_edge(follower), **keyword)
                self.assertEqual(duplicate['command_source'], 'bounded_link')
                self.assertEqual(duplicate['turn_edge_guidance']['reason'], 'REPEATED_FRAME')
                self.assertEqual(duplicate['turn_edge_guidance']['confirmation_frames'], 1)
                guided = self.evaluate(follower, self.single_edge(follower))
                self.assertEqual(guided['command_source'], 'turn_visual')
                duplicate = self.evaluate(follower, self.single_edge(follower),
                                          identity=follower.last_visual_frame_id,
                                          received_ns=follower.last_visual_capture_ns)
                self.assertEqual(duplicate['command_source'], 'bounded_link')
                self.assertFalse(duplicate['turn_edge_guidance']['valid'])

    def test_changed_stream_or_source_cannot_borrow_prior_horizon(self):
        for change in ({'stream':'other_stream'}, {'source':'other_source'}):
            with self.subTest(change=change):
                follower = self.turn_fixture()
                self.prime_direction(follower)
                self.evaluate(follower, self.single_edge(follower))
                self.assertEqual(self.evaluate(follower, self.single_edge(follower))['command_source'], 'turn_visual')
                for _ in range(3):
                    decision = self.evaluate(follower, self.single_edge(follower), **change)
                    self.assertEqual(decision['command_source'], 'bounded_link')
                    self.assertFalse(decision['turn_edge_guidance']['valid'])
                    self.assertEqual(len(follower.turn_horizon_rows), 0)

    def test_original_dual_line_reacquire_still_finishes_and_restores_normal_speed(self):
        for action in ('left', 'right'):
            with self.subTest(action=action):
                follower = self.turn_fixture(action)
                self.prime_direction(follower)
                self.evaluate(follower, self.single_edge(follower))
                self.assertEqual(self.evaluate(follower, self.single_edge(follower))['command_source'], 'turn_visual')
                observed = outlet_at(direction=action.upper())
                first = self.evaluate(follower, observed)
                self.assertEqual(first['state'], 'REACQUIRE')
                self.assertEqual(first['reacquired_frames'], 1)
                self.assertEqual(first['proposal_si'][0], follower.config.approach_m_s)
                self.assertEqual(first['command_source'], 'vision')
                duplicate = self.evaluate(follower, observed, identity=follower.last_visual_frame_id)
                self.assertEqual(duplicate['reacquired_frames'], 1)
                self.assertFalse(duplicate['junction_complete'])
                self.assertEqual(self.evaluate(follower, observed)['reacquired_frames'], 2)
                complete = self.evaluate(follower, observed)
                self.assertEqual(complete['state'], 'TRACK')
                self.assertTrue(complete['junction_complete'])
                self.assertEqual(complete['command_source'], 'vision')
                self.assertEqual(complete['proposal_si'][0], follower.config.forward_m_s)
                self.assertLessEqual(abs(complete['proposal_si'][2]), follower.config.max_yaw_rad_s)


if __name__ == '__main__':
    unittest.main()
