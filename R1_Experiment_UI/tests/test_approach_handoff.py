"""Observed inlet connections hand off only to APPROACH, never directly to TURN."""
from copy import deepcopy
import unittest

from V10_REAL.road_follow import RoadFollower, load_road_config


def scene(*, connections=(), ends=False, row=115, short=False, shared=9, pair=True, opposite=None):
    span = 30 if connections else 60
    lane = ({'left':[[70,row],[20,row+span]],'right':[[250,row],[300,row+span]],
             'shared_rows':span+1,'center_x_px':162.,'source':None} if pair else None)
    if short:
        lane = {'left':[[31,row],[15,row+shared-1]],'right':[[295,row],[310,row+shared-1]],
                'shared_rows':shared,'center_x_px':162.,'source':'short_border_pair'}
    corners = {'left':31 if short else 70,'right':295 if short else 250}
    arms = {side:{'corner':[corners[side],row], 'inlet_end':[corners[side],row],
                  'arm':[[0,row],[corners[side],row]] if side == 'left' else [[corners[side],row],[319,row]]}
            for side in connections}
    end = {'row_px':row,'kind':'paired_tape_ends','side_support':.9} if ends else None
    far = {'row_px':opposite,'kind':'far_opposite_trace'} if opposite is not None else None
    return {'ibvs_features':{'samples':[{'row':124,'center':162.}] if pair and not short else [],
                             'reason':'SHORT_BORDER_TAPE_PAIR' if short else
                                      'ROWS_UNSUPPORTED' if pair and connections else None},
            'image_plane':lane, 'inlet_arms':arms,'inlet_paired_ends':end,
            'pixel_transverse':far or end,'pixel_opposite_tape':far,
            'junction_visual':{'exits':{},'crossing':{'boundaries':[],'image_height_px':240,
                                                    'inlet_visible':bool(arms),'pair_visible':bool(lane)},
                               'reacquire':{'dual_boundary':bool(lane),'inlet_like':bool(arms)}}}


class ApproachHandoffTest(unittest.TestCase):
    def follower(self):
        return RoadFollower(load_road_config('configs/north_left_sign_exit.json'))

    def feed(self, follower, observation, identity, *, stamp=None, stream='one'):
        stamp = identity*60_000_000 if stamp is None else stamp
        meta = {'frame_id':identity,'received_ns':stamp,'capture_requested_ns':stamp,
                'stream':stream,'source':'offline_fixture'}
        return follower.update(meta, observation, stamp)

    def inlet(self, follower):
        self.assertEqual(self.feed(follower, scene(), 0)['state'], 'TRACK')
        self.assertEqual(self.feed(follower, scene(), 1)['state'], 'TRACK')

    def admitted(self):
        follower = self.follower()
        self.inlet(follower)
        first = self.feed(follower, scene(connections=('left','right'),ends=True), 2)
        self.assertEqual(first['state'], 'TRACK')
        admitted = self.feed(follower, scene(connections=('left','right'),ends=True), 3)
        self.assertEqual(admitted['state'], 'APPROACH')
        return follower, admitted

    def test_repeated_real_connections_and_ends_enter_before_pair_disappears(self):
        follower, decision = self.admitted()
        evidence = decision['approach_handoff']
        self.assertEqual(decision['approach_entry_source'], 'observed_inlet_connection_handoff')
        self.assertEqual(evidence['connection_counts'], {'left':2,'right':2})
        self.assertEqual(evidence['transition_frames'], [2,3])
        self.assertFalse(evidence['allows_turn'])
        self.assertFalse(evidence['allows_exit_history'])
        self.assertIsNone(follower.opposite_row)
        self.assertFalse(follower.approach_started_with_far_tape)
        self.assertFalse(any(row is not None for row in follower.far_rows))
        self.assertFalse(decision['selected_exit_confirmed'])
        self.assertEqual(decision['proposal_si'], (.012,0.,0.))

    def test_two_contracting_short_pairs_can_handoff_without_strong_far(self):
        follower = self.follower()
        self.inlet(follower)
        first = self.feed(follower, scene(connections=('left','right'),short=True,shared=9), 2)
        self.assertEqual(first['state'], 'TRACK')
        second = self.feed(follower, scene(connections=('left','right'),short=True,shared=8), 3)
        self.assertEqual(second['state'], 'APPROACH')
        self.assertEqual(second['approach_handoff']['transition_frames'], [2,3])
        self.assertFalse(second['approach_handoff']['allows_turn'])

    def test_single_corner_single_candidate_and_plain_band_cannot_handoff(self):
        for case in ('single_corner','single_candidate','plain_band','disconnected_geometry','wrong_end_row'):
            with self.subTest(case=case):
                follower = self.follower()
                self.inlet(follower)
                for identity in range(2,6):
                    observation = scene(connections=('left','right'), ends=case != 'single_candidate' or identity == 2)
                    if case == 'single_corner': observation['inlet_arms'].pop('right')
                    if case == 'plain_band':
                        observation = scene()
                        observation['pixel_transverse'] = {'row_px':112,'kind':'transverse_tape_candidate'}
                    if case == 'disconnected_geometry': observation['inlet_arms']['right']['inlet_end'] = [100,115]
                    if case == 'wrong_end_row':
                        observation['inlet_paired_ends']['row_px'] = 90
                    decision = self.feed(follower, observation, identity)
                    self.assertNotEqual(decision['state'], 'APPROACH')
                    self.assertFalse(decision.get('approach_handoff',{}).get('ready_to_approach'))

    def test_no_inlet_pair_history_or_repeated_old_frame_cannot_admit(self):
        follower = self.follower()
        cold = self.feed(follower, scene(connections=('left','right'),short=True), 0)
        self.assertNotEqual(cold['state'], 'APPROACH')
        follower = self.follower()
        self.inlet(follower)
        observation = scene(connections=('left','right'),ends=True)
        self.feed(follower, observation, 2)
        for _ in range(3):
            decision = self.feed(follower, observation, 2)
            self.assertEqual(decision['state'], 'TRACK')
        decision = self.feed(follower, scene(connections=('left','right')), 3)
        self.assertEqual(decision['state'], 'TRACK')

    def test_changed_stream_or_image_gap_discards_pending_handoff(self):
        for change in ('stream','gap'):
            with self.subTest(change=change):
                follower = self.follower()
                self.inlet(follower)
                self.feed(follower, scene(connections=('left','right'),ends=True), 2)
                decision = self.feed(follower, scene(connections=('left','right'),ends=True), 3,
                                     stream='other' if change == 'stream' else 'one',
                                     stamp=500_000_000 if change == 'gap' else None)
                self.assertNotEqual(decision['state'], 'APPROACH')
                self.assertFalse(decision['approach_handoff']['ready_to_approach'])
                self.assertEqual(decision['approach_handoff']['reset_reason'],
                                 'STREAM_CHANGED' if change == 'stream' else 'FRAME_GAP')

    def test_current_connections_maintain_and_only_real_progress_refreshes_guard(self):
        follower, decision = self.admitted()
        initial_deadline = follower.deadline_ns
        full_pair = self.feed(follower, scene(), 4)
        self.assertEqual(full_pair['state'], 'APPROACH')
        self.assertTrue(full_pair['approach_handoff']['continuous_full_inlet_pair'])
        self.assertEqual(follower.deadline_ns, initial_deadline)
        missing_pair = scene(connections=('left','right'),pair=False)
        maintained = self.feed(follower, missing_pair, 5)
        self.assertEqual(maintained['state'], 'APPROACH')
        self.assertTrue(maintained['approach_handoff']['maintain_approach'])
        self.assertEqual(follower.deadline_ns, initial_deadline)
        for identity in (6,7):
            progress = self.feed(follower, scene(connections=('left','right'),pair=False,row=117), identity)
        self.assertEqual(progress['state'], 'APPROACH')
        self.assertGreater(follower.deadline_ns, initial_deadline)
        self.assertEqual(follower.approach_total_deadline_ns-follower.started_ns, 20_000_000_000)
        stamp, identity = 420_000_000, 8
        while stamp < follower.deadline_ns:
            stamp = min(stamp+200_000_000, follower.deadline_ns)
            decision = self.feed(follower, scene(connections=('left','right'),pair=False,row=117), identity,stamp=stamp)
            identity += 1
        self.assertEqual(decision['state'], 'APPROACH_VISUAL_PROGRESS_TIMEOUT')
        self.assertFalse(follower.junction_complete)

    def test_far_trace_must_be_associated_and_never_becomes_strong_far(self):
        follower, _ = self.admitted()
        self.feed(follower, scene(connections=('left','right'),pair=False,opposite=94), 4)
        self.feed(follower, scene(connections=('left',),pair=False,opposite=94), 5)
        guided = self.feed(follower, scene(pair=False,opposite=95), 6)
        self.assertEqual(guided['state'], 'APPROACH')
        self.assertTrue(guided['approach_handoff']['current_boundary_observed'])
        self.assertFalse(any(row is not None for row in follower.far_rows))
        self.assertIsNone(follower.opposite_row)
        short_gap = self.feed(follower, scene(pair=False), 7)
        self.assertEqual(short_gap['state'], 'APPROACH')
        mismatched = self.feed(follower, scene(pair=False,opposite=140), 8)
        self.assertEqual(mismatched['state'], 'APPROACH_JUNCTION_EVIDENCE_LOST')

    def test_connection_jump_revokes_the_admitted_handoff(self):
        follower, _ = self.admitted()
        jumped = self.feed(follower,scene(connections=('left','right'),ends=True,pair=False,row=150),4)
        self.assertEqual(jumped['state'],'APPROACH_JUNCTION_EVIDENCE_LOST')
        self.assertFalse(jumped['approach_handoff']['admitted'])
        self.assertFalse(jumped['approach_handoff']['maintain_approach'])
        self.assertEqual(jumped['approach_handoff']['reset_reason'],'CONNECTION_ASSOCIATION_LOST')
