"""Explicit resume is a new operator action; no device or live images used."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, monotonic_ns
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch, MagicMock

import cv2
import numpy as np

from desktop_view import DesktopControls
from lab_service import Lab
from motion import Scope
from V10_REAL.junction_visual import _motion_features, paused_scene_match
from V10_REAL.road_follow import RoadFollower, load_road_config
from test_road_follow import history_scene
from test_sign_exit import pixels
from V10_REAL.sign_exit import observe_papers
import main


def anchor():
    rng = np.random.default_rng(29)
    gray = np.full((240, 320), 150, np.uint8)
    for x, y in rng.integers((15,100), (300,185), size=(80,2)):
        cv2.rectangle(gray, (int(x),int(y)), (int(x+3),int(y+3)), 25, -1)
    return {'motion_features':_motion_features(gray)}


class DesktopResumeTest(unittest.TestCase):
    def test_desktop_launch_connects_camera_without_starting_trial(self):
        with patch('sys.argv', ['main.py','serve','--desktop','--road-follow','--usb-motion']), \
                patch('main.Lab') as maker, patch('main.LocalServer') as server, \
                patch('main.output'), patch('desktop_view.run_desktop'), patch('main.webbrowser.open') as browser:
            main.serve(main.arguments())
        lab = maker.return_value
        lab.connect.assert_called_once_with(usb_video=True, site_confirmed=True, motors_isolated=False)
        lab.grant.assert_not_called()
        lab.begin_desktop_trial.assert_not_called()
        browser.assert_not_called()

    def test_pause_at_junction_preserves_scene_and_requires_explicit_resume(self):
        config = load_road_config('configs/north_left_sign_exit.json')
        with TemporaryDirectory() as root:
            lab = Lab(Path(root), road_follow_mode=True, usb_motion=True, road_config=config)
            try:
                now = monotonic_ns()
                lab.connected = True
                lab.source = {'kind':'car_usb', 'stationary':False, 'pre_rotation_deg':0}
                lab.stream_tag = 'resume_fixture'
                lab.usb_state = {'phase':'connected', 'xyz':True, 'motion_mux':True}
                lab.received.append(now)
                scope = Scope('fixture','road_follow',monotonic()+55,(.02,0,.13),(1,-1,-1),55,'fixture',('navigation',))
                lab.motion.grant(scope)
                token = lab.motion.claim('navigation', expected_scope=scope)
                follower = RoadFollower(config)
                follower.state = 'APPROACH'
                follower.tracked_inlet = True
                follower.deadline_ns = now+2_000_000_000
                follower.approach_total_deadline_ns = now+8_000_000_000
                follower.previous_junction_visual = anchor()
                follower.sign_context_confirmed = True
                lab.road_follow_arm = {'scope':scope,'token':token,'stream':lab.stream_tag,
                                       'follower':follower,'started_ns':now-1,'id':'fixture'}
                lab.received.append(monotonic_ns())
                lab.motion.stop('DESKTOP_PAUSE', revoke=True)
                checkpoint = lab.desktop_pause
                self.assertIsNotNone(checkpoint)
                self.assertIsNone(lab.road_follow_arm)
                self.assertIsNone(lab.motion.snapshot()['owner'])
                meta = {'stream':lab.stream_tag,'source':'car_usb','frame_id':99,'received_ns':monotonic_ns()}
                vision = {'junction_visual':follower.previous_junction_visual}
                paused = lab._road_decision(meta, vision, monotonic_ns())
                self.assertEqual(paused['state'], 'PAUSED')
                self.assertTrue(paused['resume_available'])
                self.assertIsNone(paused['command_source'])
                self.assertEqual(paused['proposal_si'], (0.,0.,0.))
                ui = {'connected':True,'usb':lab.usb_state,'source':lab.source,
                      'road_follow_mode':True,'usb_motion_mode':True,'frame_fresh':True,
                      'road_follow':paused,'motion':{'owner':None,'pending':None}}
                self.assertTrue(DesktopControls(lab).availability(ui)[0])
                lab.frames.append({'meta':meta,'vision':vision,'road_follow':paused})
                lab.wheels = {'host_monotonic_ns':monotonic_ns(),'wheel_cm_s_vendor':[0.,0.,0.,0.]}
                # A fresh grant alone must not resume any movement.
                lab.motion.grant(scope)
                self.assertIsNone(lab.motion.snapshot()['owner'])
                self.assertIs(lab.desktop_pause, checkpoint)
                with patch.object(lab.record, 'status', return_value={'state':'recording'}):
                    result = lab.begin_road_follow(resume=checkpoint)
                self.assertTrue(result['armed'])
                resumed = lab.road_follow_arm['follower']
                self.assertEqual(resumed.state, 'APPROACH')
                self.assertTrue(resumed.sign_context_confirmed)
                self.assertEqual(resumed.reacquired_frames, 0)
                self.assertIsNone(resumed.previous_junction_visual)
                self.assertIsNone(lab.desktop_pause)
            finally:
                lab.close()

    def test_resume_does_not_reset_active_time_budget_or_count_paused_frames(self):
        f = RoadFollower(load_road_config('configs/north_left_sign_exit.json'))
        f.state = 'APPROACH'
        f.deadline_ns = 3_000_000_000
        f.approach_total_deadline_ns = 10_000_000_000
        f.reacquired_frames = 2
        f.sign_exit_history.missing = 1
        f.resume_after_pause(2_000_000_000, 22_000_000_000)
        self.assertEqual(f.deadline_ns, 23_000_000_000)
        self.assertEqual(f.approach_total_deadline_ns, 30_000_000_000)
        self.assertEqual(f.reacquired_frames, 0)
        self.assertEqual(f.sign_exit_history.missing, 0)
        self.assertIsNone(f.last_visual_capture_ns)

    def test_pause_matching_rejects_missing_or_displaced_scene(self):
        from copy import deepcopy
        cfg = load_road_config('configs/north_left_sign_exit.json')
        original = anchor()
        self.assertTrue(paused_scene_match(original, original, cfg)['matched'])
        self.assertFalse(paused_scene_match(original, {}, cfg)['matched'])
        moved = deepcopy(original)
        moved['motion_features']['points'] = [[x+40,y] for x,y in moved['motion_features']['points']]
        self.assertFalse(paused_scene_match(original, moved, cfg)['matched'])

    def test_target_history_can_be_sequential_but_unseen_exit_cannot_pass(self):
        cfg = load_road_config('configs/north_left_sign_exit.json')
        for action, expected in (('left',True),('right',False)):
            cfg = replace(cfg, route=replace(cfg.route, action=action))
            f = RoadFollower(cfg)
            f.confirmed_arms = {'left','right'}
            f.far_rows.extend([93,93])
            for i in range(2):
                vision = history_scene(93, structure=True, center=162.)
                vision['junction_visual']['exits']['left']['candidate'] = False
                vision['junction_visual']['exits']['right'] = {'connected':True, 'dual_boundary':False, 'candidate':False}
                vision['turn_papers'] = {'boxes':[[30,120+i*2,110,150+i*2],[210,120+i*2,290,150+i*2]],
                                         'image_height_px':240, 'bottom_clipped':False}
                f.update({'received_ns':i*60_000_000,'frame_id':i,'stream':'one','source':'offline_fixture'},vision,i*60_000_000)
            self.assertEqual(f.sign_exit_result['approach_supported'], expected)

    def test_clipped_sign_progress_reaches_exit_within_configured_total_budget(self):
        cfg = load_road_config('configs/north_left_sign_exit.json')
        f = RoadFollower(cfg)
        states = []
        for i, top in enumerate(list(range(120,226))+[None,None]):
            vision = history_scene(93, structure=True, center=162. if i<2 else None) if i<3 else history_scene(None)
            vision['turn_papers'] = observe_papers(pixels(top))
            stamp = i*100_000_000
            result = f.update({'received_ns':stamp,'frame_id':i,'stream':'one','source':'offline_fixture'}, vision, stamp)
            states.append(result['state'])
        self.assertEqual(states[-1], 'TURN')
        self.assertEqual(cfg.approach_timeout_s, 20.)
        self.assertNotIn('APPROACH_VISUAL_PROGRESS_TIMEOUT', states)
