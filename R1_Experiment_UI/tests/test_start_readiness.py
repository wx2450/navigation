"""No hardware: fresh zero feedback must not make an old paused image usable."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from desktop_view import DesktopControls
from lab_service import Lab, RoadStartNotReady
from V10_REAL.road_follow import load_road_config


class StartReadinessTest(unittest.TestCase):
    def rig(self, root):
        lab = Lab(Path(root), road_follow_mode=True, usb_motion=True,
                  road_config=load_road_config('configs/north_left_sign_exit.json'))
        lab.source = {'kind':'car_usb', 'stationary':False}
        lab.stream_tag = 'fixture'
        lab.connected = True
        lab.usb_state = {'phase':'connected', 'xyz':True, 'motion_mux':True}
        lab.wheels = {'request_ns':1000,'host_monotonic_ns':1000,'wheel_cm_s_vendor':[0.,0.,0.,0.]}
        return lab

    def frame(self, request=1000):
        return {'meta':{'stream':'fixture','source':'car_usb','received_ns':request,
                        'capture_requested_ns':request}, 'road_follow':{'state':'TRACK'},
                'vision':{'ibvs_features':{'samples':[{'row':124,'center':162.}]}}}

    def test_zero_first_waits_for_post_grant_control_image(self):
        with TemporaryDirectory() as root:
            lab = self.rig(root)
            try:
                old, fresh = self.frame(0), self.frame()
                with patch('lab_service.monotonic_ns', return_value=1000), \
                        patch.object(lab, 'grant'), patch.object(lab, 'start_recording'), \
                        patch.object(lab, 'get_frame', side_effect=[old, old, fresh]) as get_frame, \
                        patch.object(lab, 'begin_road_follow', return_value={'armed':True}) as begin:
                    result = lab.begin_desktop_trial(Event())
                self.assertTrue(result['armed'])
                self.assertEqual(get_frame.call_count, 3)
                begin.assert_called_once()
            finally:
                lab.close()

    def test_prepare_timeout_keeps_healthy_pause_and_reports_only_missing_image(self):
        with TemporaryDirectory() as root:
            lab = self.rig(root)
            try:
                checkpoint = {'stream':lab.stream_tag,'route':lab.road_config.route}
                lab.desktop_pause = checkpoint
                with patch('lab_service.monotonic_ns', return_value=1000), \
                        patch.object(lab, 'grant'), patch.object(lab, 'start_recording'), \
                        patch.object(lab, 'get_frame', return_value=self.frame(0)), \
                        patch.object(lab, 'begin_road_follow') as begin:
                    with self.assertRaisesRegex(RoadStartNotReady, '新控制图'):
                        lab.begin_desktop_trial(Event())
                self.assertIs(lab.desktop_pause, checkpoint)
                self.assertIsNone(lab.motion.snapshot()['owner'])
                begin.assert_not_called()
            finally:
                lab.close()

    def test_preflight_names_stale_image_and_does_not_claim_control(self):
        with TemporaryDirectory() as root:
            lab = self.rig(root)
            try:
                scope = Mock(phase='road_follow')
                frame = self.frame(-lab.road_config.frame_max_ns-31_000_000)
                with patch.object(lab.motion, 'snapshot', return_value={'scope':scope}), \
                        patch.object(lab.record, 'status', return_value={'state':'recording'}), \
                        patch.object(lab, 'get_frame', return_value=frame), \
                        patch('lab_service.monotonic_ns', return_value=1000), \
                        patch.object(lab.motion, 'claim') as claim:
                    with self.assertRaises(RoadStartNotReady) as caught:
                        lab.begin_road_follow()
                self.assertEqual(len(caught.exception.reasons), 1)
                self.assertIn('控制图龄', str(caught.exception))
                self.assertTrue(caught.exception.retryable)
                claim.assert_not_called()
            finally:
                lab.close()

    def test_ui_distinguishes_scene_mismatch_from_absent_checkpoint(self):
        status = {'connected':True,'road_follow_mode':True,'usb_motion_mode':True,
                  'usb':{'phase':'connected'},'source':{'kind':'car_usb'},'frame_fresh':True,
                  'motion':{},'road_follow':{'state':'TRACK','pause_context_present':True,
                                            'resume_available':False,'resume_reject_reason':'PAUSE_SCENE_CHANGED'}}
        enabled, _, notice = DesktopControls(None).availability(status)
        self.assertFalse(enabled)
        self.assertIn('保留了暂停记录', notice)
        self.assertIn('不匹配', notice)
        controls = DesktopControls(None)
        controls.message = '暂不能开始：等待授权后的新控制图（300ms以内）'
        status['road_follow'] = {'state':'PAUSED','pause_context_present':True,
                                 'resume_available':True,'resume_state':'APPROACH'}
        enabled, _, notice = controls.availability(status)
        self.assertTrue(enabled)
        self.assertIn('等待授权后的新控制图', notice)
        self.assertIn('重试', notice)
