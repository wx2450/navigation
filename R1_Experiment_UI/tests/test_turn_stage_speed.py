"""Stage-specific TURN permission; generated features and authority only, no hardware."""
from dataclasses import asdict, replace
from tempfile import TemporaryDirectory
from time import monotonic, monotonic_ns
import unittest
from unittest.mock import patch

from lab_service import Lab
from motion import Authority, Scope, ROAD_FOLLOW_PHASE
from V10_REAL.road_follow import DEFAULT_ROAD_CONFIG, RoadFollower, load_road_config, propose
from V10_REAL.sign_exit import observe_papers
from test_road_follow import fixture_motion, history_scene, outlet_at, vision_at
from test_sign_exit import pixels, TOPS


class TurnStageSpeedTest(unittest.TestCase):
    def config(self):
        return load_road_config('configs/north_left_sign_exit.json')

    def scope(self, *, stage=True):
        cfg = self.config()
        return Scope('software fixture', ROAD_FOLLOW_PHASE, monotonic()+55,
                     (cfg.forward_m_s, 0., cfg.normal_yaw_cap_rad_s), (1,-1,-1), 55., 'fixture', ('navigation',),
                     turn_max_si=self.turn_speeds() if stage else None)

    def turn_speeds(self):
        cfg = self.config()
        return cfg.turn_forward_m_s, 0., cfg.turn_yaw_rad_s

    def frame(self, identity=1):
        stamp = monotonic_ns()
        return {'frame_id':identity, 'received_ns':stamp, 'capture_requested_ns':stamp,
                'source':'car_usb', 'stream':'stage_fixture'}

    def decision(self, state='TURN', source='bounded_link'):
        return {'state':state, 'command_source':source, 'state_deadline_ns':monotonic_ns()+5_000_000_000}

    def authority(self, *, stage=True):
        authority = Authority(lambda *_:None, road_frame_max_ns=300_000_000)
        scope = self.scope(stage=stage)
        authority.grant(scope)
        return authority, authority.claim('navigation', expected_scope=scope)

    def turn_result(self):
        cfg = self.config()
        follower = RoadFollower(cfg)
        sequence = (*TOPS, None, None)
        start = monotonic_ns()-(len(sequence)-1)*60_000_000
        for index, top in enumerate(sequence):
            vision = (history_scene(92+index, structure=True, center=162. if index < 2 else None)
                      if index < 3 else history_scene(None))
            vision['turn_papers'] = observe_papers(pixels(top))
            stamp = start+index*60_000_000
            meta = {'frame_id':index+1, 'received_ns':stamp, 'capture_requested_ns':stamp,
                    'source':'car_usb', 'stream':'stage_fixture'}
            result = follower.update(meta, vision, stamp)
        return follower, meta, result

    def test_real_profile_turn_reaches_lab_without_combined_speed_reduction(self):
        follower, meta, decision = self.turn_result()
        self.assertEqual(decision['state'], 'TURN')
        search = (min(follower.config.forward_m_s,follower.config.turn_forward_m_s),0.,follower.config.turn_yaw_rad_s)
        self.assertEqual(decision['proposal_si'], search)
        with TemporaryDirectory() as root:
            lab = Lab(root, road_follow_mode=True, usb_motion=True, road_config=self.config())
            try:
                scope = self.scope()
                lab.motion.grant(scope)
                token = lab.motion.claim('navigation', expected_scope=scope)
                lab.road_follow_arm = {'scope':scope, 'token':token, 'started_ns':meta['received_ns']-1,
                                       'stream':meta['stream'], 'id':'fixture', 'follower':follower}
                decision = {**decision, 'trial_id':'fixture'}
                entry = {'meta':meta, 'road_follow':decision}
                result = lab._update_road_follow(lab.motion.snapshot(), entry, None)
                self.assertEqual(result['pending']['speeds'], search)
                self.assertEqual(result['pending']['road_state'], 'TURN')
                self.assertEqual(result['scope'].max_si, (follower.config.forward_m_s, 0., follower.config.normal_yaw_cap_rad_s))
            finally:
                lab.close()

    def test_other_states_keep_normal_permission_even_with_turn_permission_present(self):
        cfg = self.config()
        for state, normal in (('TRACK', cfg.forward_m_s), ('APPROACH', cfg.approach_m_s), ('REACQUIRE', cfg.approach_m_s)):
            with self.subTest(state=state):
                authority, token = self.authority()
                decision = self.decision(state, 'vision')
                with self.assertRaises(ValueError):
                    authority.command(token, self.turn_speeds(), 1.,
                                      visual_frame=self.frame(), road_decision=decision)
                self.assertIsNone(authority.snapshot()['pending'])
                authority.command(token, (normal, 0., 0.), 1.,
                                  visual_frame=self.frame(), road_decision=decision)
                self.assertEqual(authority.snapshot()['pending']['speeds'], (normal, 0., 0.))

    def test_follower_reacquire_and_track_keep_original_forward_speeds(self):
        follower, meta, _ = self.turn_result()
        states = []
        for index in range(6):
            stamp = meta['received_ns']+(index+1)*60_000_000
            with patch('V10_REAL.road_follow.visual_motion', side_effect=fixture_motion):
                decision = follower.update({**meta, 'frame_id':100+index, 'received_ns':stamp,
                                            'capture_requested_ns':stamp}, outlet_at(), stamp)
            states.append(decision['state'])
            if decision['state'] == 'REACQUIRE':
                self.assertEqual(decision['proposal_si'][0], follower.config.approach_m_s)
            if decision['state'] == 'TRACK':
                self.assertEqual(decision['proposal_si'][0], follower.config.forward_m_s)
        self.assertIn('REACQUIRE', states)
        self.assertEqual(states[-1], 'TRACK')

    def test_invalid_turn_speed_context_or_evidence_never_creates_pending_motion(self):
        cases = ('forward_over', 'yaw_over', 'lateral', 'wrong_command_source', 'wrong_image_source',
                 'expired_state', 'stale_image', 'expired_scope', 'missing_stage_permission')
        for case in cases:
            with self.subTest(case=case):
                authority, token = self.authority(stage=case != 'missing_stage_permission')
                frame, decision, speeds = self.frame(), self.decision(), self.turn_speeds()
                if case == 'forward_over': speeds = (speeds[0]+.001, 0., speeds[2])
                if case == 'yaw_over': speeds = (speeds[0], 0., speeds[2]+.001)
                if case == 'lateral': speeds = (speeds[0], .001, speeds[2])
                if case == 'wrong_command_source': decision['command_source'] = 'vision'
                if case == 'wrong_image_source': frame['source'] = 'offline_replay'
                if case == 'expired_state': decision['state_deadline_ns'] = monotonic_ns()-1
                if case == 'stale_image': frame['capture_requested_ns'] -= 301_000_000
                if case == 'expired_scope': authority.scope = replace(authority.scope, deadline=monotonic()-1)
                with self.assertRaises(ValueError):
                    authority.command(token, speeds, 1., visual_frame=frame, road_decision=decision)
                self.assertIsNone(authority.snapshot()['pending'])

    def test_repeated_image_cannot_refresh_turn_or_extend_action_budget(self):
        authority, token = self.authority()
        frame, decision = self.frame(), self.decision()
        authority.command(token, self.turn_speeds(), 1., visual_frame=frame, road_decision=decision)
        old = authority.snapshot()['pending'].copy()
        with self.assertRaises(ValueError):
            authority.command(token, self.turn_speeds(), 1., visual_frame=frame, road_decision=decision)
        self.assertEqual(authority.snapshot()['pending'], old)

    def test_grant_requires_separate_config_matched_turn_permission(self):
        cfg = self.config()
        with TemporaryDirectory() as root:
            lab = Lab(root, road_follow_mode=True, usb_motion=True, road_config=cfg)
            try:
                lab.connected, lab.stream_tag = True, 'stage_fixture'
                lab.source = {'kind':'car_usb', 'stationary':False}
                lab.usb_state = {'phase':'connected', 'xyz':True, 'motion_mux':True}
                document = {'phase':ROAD_FOLLOW_PHASE, 'route':asdict(cfg.route),
                    'scope_seconds':55., 'max_action_seconds':55.,
                    'max_si':[cfg.forward_m_s,0.,cfg.normal_yaw_cap_rad_s],
                    'turn_max_si':list(self.turn_speeds()), 'axis_signs':[1,-1,-1],
                    'area':'software fixture', 'evidence':'fixture, no device', 'stopping_evidence':'fixture',
                    'monitor_present':True, 'physical_stop_verified':True, 'clearance_verified':True,
                    'explicit_approval':True, 'direction_mapping_reviewed':True, 'turn_position_reviewed':True,
                    'stop_at_turn_position':cfg.stop_at_turn_position, 'approach_upper_s':cfg.approach_timeout_s,
                    'frame_max_ms':cfg.frame_max_ms}
                with patch.object(lab.record, 'status', return_value={'state':'recording'}):
                    lab.grant(document)
                    self.assertEqual(lab.motion.snapshot()['scope'].turn_max_si, self.turn_speeds())
                    lab.motion.stop('FIXTURE_RESET', revoke=True)
                    for caps in (None, [cfg.turn_forward_m_s*.9,0.,cfg.turn_yaw_rad_s],
                                 [cfg.turn_forward_m_s,0.,cfg.turn_yaw_rad_s*.9],
                                 [cfg.turn_forward_m_s,.001,cfg.turn_yaw_rad_s],
                                 [cfg.turn_forward_m_s+.001,0.,cfg.turn_yaw_rad_s],
                                 [cfg.turn_forward_m_s,0.,cfg.turn_yaw_rad_s+.001]):
                        with self.subTest(turn_caps=caps), self.assertRaises(ValueError):
                            lab.grant({**document, 'turn_max_si':caps})
                        self.assertIsNone(lab.motion.snapshot()['scope'])
                    with self.assertRaises(ValueError):
                        lab.grant({**document, 'max_si':[cfg.turn_forward_m_s,0.,cfg.normal_yaw_cap_rad_s]})
            finally:
                lab.close()

    def test_only_turn_slows_while_normal_following_and_its_permission_are_restored(self):
        cfg = self.config()
        for name in ('forward_m_s', 'approach_m_s', 'max_yaw_rad_s', 'gain_rad_s_per_px',
                     'normal_yaw_cap_rad_s', 'approach_max_yaw_rad_s'):
            self.assertEqual(getattr(cfg, name), getattr(DEFAULT_ROAD_CONFIG, name))
        self.assertEqual((cfg.turn_forward_m_s, cfg.turn_yaw_rad_s, cfg.frame_max_ms), (.04, .26*2/3, 300))
        self.assertAlmostEqual(cfg.turn_gain_rad_s_per_px, DEFAULT_ROAD_CONFIG.gain_rad_s_per_px*2/3)
        self.assertEqual((cfg.approach_timeout_s,cfg.turn_timeout_s,cfg.reacquire_timeout_s,cfg.lease_ms),
                         (20.,15.,2.,240))
        for center in (130., 160., 180., None):
            meta = self.frame()
            old = propose(meta, vision_at(center), meta['received_ns'], DEFAULT_ROAD_CONFIG)
            new = propose(meta, vision_at(center), meta['received_ns'], cfg)
            self.assertEqual(new['proposal_si'], old['proposal_si'])


if __name__ == '__main__':
    unittest.main()
