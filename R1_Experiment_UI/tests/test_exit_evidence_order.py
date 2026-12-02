"""Feature fixtures: target exit measurements can precede global T confirmation."""
from dataclasses import replace
import unittest

from V10_REAL.road_follow import JunctionRoute, RoadFollower, load_road_config
from V10_REAL.sign_exit import observe_papers
from test_road_follow import history_scene
from test_sign_exit import pixels


class ExitEvidenceOrderTest(unittest.TestCase):
    def rig(self, action='left'):
        config = load_road_config('configs/north_left_sign_exit.json')
        return RoadFollower(replace(config, route=JunctionRoute('REAL_MAP_V1', 'west', action)))

    def scene(self, row=None, *, center=162., connection=False, full=False,
              corner=(40, 110), candidate=True, opening=.95):
        vision = history_scene(row, center=center)
        if connection or full:
            vision['junction_visual']['exits']['left'] = {
                'connected':True, 'dual_boundary':full, 'candidate':full and candidate,
                'near_boundary':[[0, corner[1]], list(corner)], 'corner':list(corner),
                'far_boundary':[[0, row], [319, row]] if full else None,
                'open_fraction':opening if full else 0.}
        vision['turn_papers'] = observe_papers(pixels(120))
        return vision

    def advance(self, follower, identity, vision, *, timestamp=None, stream='one'):
        timestamp = identity*60_000_000 if timestamp is None else timestamp
        return follower.update({'frame_id':identity, 'received_ns':timestamp,
                                'stream':stream, 'source':'offline_fixture'}, vision, timestamp)

    def sequence(self, *, full=True, extra_connection=True, offset=0, action='left',
                 candidate=True, opening=.95):
        follower = self.rig(action)
        scenes = [self.scene(),
                  self.scene(connection=extra_connection, corner=(40+offset,112)),
                  self.scene(92, connection=True, full=full, candidate=candidate, opening=opening),
                  self.scene(93, center=None), self.scene(94, center=None)]
        results = [self.advance(follower, i, scene) for i, scene in enumerate(scenes)]
        return follower, results

    def test_complete_exit_seen_before_t_context_is_retained_and_later_used(self):
        follower, results = self.sequence()
        early = results[2]['sign_exit']
        self.assertEqual(early['reason'], 'T_STRUCTURE_HISTORY_REQUIRED')
        self.assertEqual([row['frame_id'] for row in early['exit_sources']['left']], [2])
        final = results[-1]
        self.assertEqual(final['state'], 'APPROACH')
        self.assertTrue(final['selected_exit_confirmed'])
        self.assertTrue(final['sign_exit']['approach_supported'])
        self.assertFalse(final['sign_exit']['ready_to_turn'])  # Papers have not left.
        self.assertEqual(len(final['sign_exit']['exit_sources']['left']), 1)
        self.assertEqual(len(final['sign_exit']['exit_connection_sources']['left']), 2)

    def test_partial_or_unassociated_exit_evidence_cannot_confirm_target(self):
        for options in ({'full':False}, {'extra_connection':False}, {'offset':100},
                        {'candidate':False}, {'opening':.2}, {'action':'right'}):
            with self.subTest(options=options):
                _, results = self.sequence(**options)
                self.assertFalse(results[-1]['selected_exit_confirmed'])
                self.assertFalse(results[-1]['sign_exit']['approach_supported'])
                self.assertFalse(results[-1]['sign_exit']['ready_to_turn'])

    def test_gap_cannot_reuse_earlier_complete_exit_or_connections(self):
        follower, results = self.sequence()
        self.assertTrue(results[-1]['selected_exit_confirmed'])
        timestamp = 4*60_000_000+follower.config.frame_max_ns+1
        result = self.advance(follower, 5, self.scene(95, center=None), timestamp=timestamp)
        self.assertFalse(result['selected_exit_confirmed'])
        self.assertFalse(result['sign_exit']['ready_to_turn'])
        self.assertEqual(result['sign_exit']['exit_sources']['left'], [])
        self.assertEqual(result['sign_exit']['exit_connection_sources']['left'], [])
        self.assertLessEqual(len(follower.arm_frames), 1)
        self.assertFalse(follower.confirmed_arms)

    def test_new_stream_cannot_reuse_previous_exit_measurements(self):
        follower, results = self.sequence()
        self.assertTrue(results[-1]['selected_exit_confirmed'])
        result = self.advance(follower, 5, self.scene(95, center=None), stream='two')
        self.assertFalse(result['selected_exit_confirmed'])
        self.assertFalse(result['sign_exit']['ready_to_turn'])
        self.assertEqual(result['sign_exit']['exit_sources']['left'], [])
        self.assertLessEqual(len(follower.arm_frames), 1)
        self.assertFalse(follower.confirmed_arms)


if __name__ == '__main__':
    unittest.main()
