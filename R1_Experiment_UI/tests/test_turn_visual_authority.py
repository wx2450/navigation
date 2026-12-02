"""Only current TURN evidence may use its separately configured speed limit."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, monotonic_ns
import unittest

from lab_service import Lab
from motion import Authority, Scope, ROAD_FOLLOW_PHASE
from V10_REAL.road_follow import RoadFollower, load_road_config


class TurnVisualAuthorityTest(unittest.TestCase):
    def config(self):
        return load_road_config('configs/north_left_sign_exit.json')

    def scope(self):
        cfg = self.config()
        return Scope('software fixture', ROAD_FOLLOW_PHASE, monotonic()+55,
                     (cfg.forward_m_s,0.,cfg.normal_yaw_cap_rad_s), (1,-1,-1), 55., 'fixture', ('navigation',),
                     turn_max_si=(cfg.turn_forward_m_s,0.,cfg.turn_yaw_rad_s))

    def frame(self, identity=10):
        stamp = monotonic_ns()
        return {'frame_id':identity, 'received_ns':stamp, 'capture_requested_ns':stamp,
                'source':'car_usb', 'stream':'turn_visual_fixture'}

    def decision(self, frame, source='turn_visual', state='TURN'):
        cfg = self.config()
        return {'state':state, 'command_source':source, 'junction_action':'left',
                'frame_id':frame['frame_id'], 'state_deadline_ns':monotonic_ns()+5_000_000_000,
                'proposal_si':(cfg.turn_forward_m_s,0.,cfg.turn_yaw_rad_s),
                'turn_edge_guidance':{'valid':True,'frame_id':frame['frame_id'],
                                      'stream':frame['stream'],'target_action':'left',
                                      'line':[[20,140],[100,80]]}}

    def authority(self):
        authority = Authority(lambda *_:None, road_frame_max_ns=300_000_000)
        scope = self.scope()
        authority.grant(scope)
        return authority, authority.claim('navigation', expected_scope=scope)

    def test_bounded_and_current_visual_turn_reach_pending_without_normal_scaling(self):
        for source in ('bounded_link','turn_visual'):
            with self.subTest(source=source), TemporaryDirectory() as root:
                cfg = self.config()
                lab = Lab(Path(root), road_follow_mode=True, usb_motion=True, road_config=cfg)
                try:
                    scope = self.scope()
                    lab.motion.grant(scope)
                    token = lab.motion.claim('navigation', expected_scope=scope)
                    frame = self.frame()
                    decision = {**self.decision(frame, source), 'trial_id':'fixture'}
                    lab.road_follow_arm = {'scope':scope,'token':token,'stream':frame['stream'],
                                           'started_ns':frame['received_ns']-1,'id':'fixture',
                                           'follower':RoadFollower(cfg)}
                    result = lab._update_road_follow(lab.motion.snapshot(),
                                                     {'meta':frame,'road_follow':decision}, None)
                    self.assertEqual(result['pending']['speeds'], (cfg.turn_forward_m_s,0.,cfg.turn_yaw_rad_s))
                    self.assertEqual(result['scope'].max_si, (cfg.forward_m_s,0.,cfg.normal_yaw_cap_rad_s))
                    self.assertEqual(result['pending']['command_source'], source)
                finally:
                    lab.close()

    def test_old_or_unrelated_edge_proof_cannot_borrow_turn_permission(self):
        cases = ('old_frame','wrong_stream','wrong_action','missing_proof','invalid_line',
                 'ordinary_vision','track','approach','reacquire','stale_image','expired_stage')
        for case in cases:
            with self.subTest(case=case):
                authority, token = self.authority()
                frame = self.frame()
                decision = self.decision(frame)
                if case == 'old_frame': decision['turn_edge_guidance']['frame_id'] -= 1
                if case == 'wrong_stream': decision['turn_edge_guidance']['stream'] = 'other_camera'
                if case == 'wrong_action': decision['turn_edge_guidance']['target_action'] = 'right'
                if case == 'missing_proof': decision.pop('turn_edge_guidance')
                if case == 'invalid_line': decision['turn_edge_guidance']['line'] = [[20,140]]
                if case == 'ordinary_vision': decision['command_source'] = 'vision'
                if case in ('track','approach','reacquire'): decision['state'] = case.upper()
                if case == 'stale_image': frame['capture_requested_ns'] -= 301_000_000
                if case == 'expired_stage': decision['state_deadline_ns'] = monotonic_ns()-1
                with self.assertRaises(ValueError):
                    authority.command(token, decision['proposal_si'], 1., visual_frame=frame, road_decision=decision)
                self.assertIsNone(authority.snapshot()['pending'])

    def test_reacquire_immediately_returns_to_normal_permission(self):
        authority, token = self.authority()
        cfg = self.config()
        frame = self.frame()
        authority.command(token, (cfg.turn_forward_m_s,0.,cfg.turn_yaw_rad_s), 1., visual_frame=frame,
                          road_decision=self.decision(frame))
        next_frame = self.frame(11)
        decision = self.decision(next_frame, 'vision', 'REACQUIRE')
        authority.command(token, (cfg.approach_m_s,0.,0.), 1., visual_frame=next_frame, road_decision=decision)
        pending = deepcopy(authority.snapshot()['pending'])
        self.assertEqual(pending['speeds'], (cfg.approach_m_s,0.,0.))
        self.assertEqual(pending['road_state'], 'REACQUIRE')
        self.assertEqual(authority.snapshot()['scope'].max_si, (cfg.forward_m_s,0.,cfg.normal_yaw_cap_rad_s))
        with self.assertRaises(ValueError):
            authority.command(token, (cfg.turn_forward_m_s,0.,cfg.turn_yaw_rad_s), 1.,
                              visual_frame=self.frame(12), road_decision=decision)
        self.assertEqual(authority.snapshot()['pending'], pending)
