"""Button/route tests with no real transport, camera or motion grant."""
from copy import deepcopy
import ctypes
from ctypes import wintypes as w
import os
from pathlib import Path
import tempfile
from threading import Event
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from unittest.mock import patch

from desktop_view import DesktopControls, run_desktop
from lab_service import Lab
from motion import Scope
from V10_REAL.road_follow import load_road_config


def ready_status():
    return {'connected':True, 'road_follow_mode':True, 'usb_motion_mode':True,
            'usb':{'phase':'connected'}, 'source':{'kind':'car_usb'},
            'recording':{'state':'recording'}, 'frame_fresh':True,
            'road_follow':{'state':'TRACK'},
            'road_follow_config':{'route':{'action':'left'}},
            'motion':{'scope':{'phase':'road_follow'}, 'owner':None, 'pending':None}}


def fake_lab(status=None):
    return SimpleNamespace(status=Mock(return_value=deepcopy(status if status is not None else ready_status())),
                           get_frame=Mock(return_value=None), begin_desktop_trial=Mock(),
                           select_road_direction=Mock(), motion=SimpleNamespace(stop=Mock()))


class DesktopControlsTest(unittest.TestCase):
    def finish(self, controls):
        controls.worker.join(2)
        self.assertFalse(controls.worker.is_alive())

    def test_start_click_calls_trial_preparation(self):
        lab = fake_lab()
        controls = DesktopControls(lab)
        self.assertTrue(controls.availability(lab.status())[0])
        controls.start()
        self.finish(controls)
        self.assertEqual(lab.begin_desktop_trial.call_count, 1)
        lab.motion.stop.assert_not_called()

    def test_fault_or_offline_cannot_start(self):
        for modify in (lambda s:s.update(connected=False),
                       lambda s:s['source'].update(kind='offline_replay')):
            status = ready_status()
            modify(status)
            lab, controls = fake_lab(status), None
            controls = DesktopControls(lab)
            self.assertFalse(controls.availability(status)[0])
            controls.start()
            self.finish(controls)
            lab.begin_desktop_trial.assert_not_called()
        status = ready_status()
        status.update(connected=False, stream_error='需要识别到唯一小车，当前数量 0')
        ready, _, notice = DesktopControls(fake_lab(status)).availability(status)
        self.assertFalse(ready)
        self.assertIn('当前数量 0', notice)

    def test_click_can_prepare_idle_recording_without_prior_chat_grant(self):
        status = ready_status()
        status['motion']['scope'] = None
        status['recording']['state'] = 'idle'
        lab = fake_lab(status)
        controls = DesktopControls(lab)
        self.assertTrue(controls.availability(status)[0])
        controls.start()
        self.finish(controls)
        self.assertEqual(lab.begin_desktop_trial.call_count, 1)

    def test_stop_is_immediate_even_when_start_worker_is_blocked(self):
        lab = fake_lab()
        entered, release = Event(), Event()
        def starting(_cancel):
            entered.set()
            release.wait(2)
        lab.begin_desktop_trial.side_effect = starting
        controls = DesktopControls(lab)
        controls.start()
        self.assertTrue(entered.wait(1))
        controls.stop()
        lab.motion.stop.assert_called_with('DESKTOP_PAUSE', revoke=True)
        self.assertFalse(controls.start())  # no second queued start
        release.set()
        self.finish(controls)
        self.assertEqual(lab.begin_desktop_trial.call_count, 1)
        self.assertTrue(controls.cancel.is_set())

    def test_direction_is_locked_during_trial(self):
        status = ready_status()
        status['motion']['owner'] = 'navigation'
        controls = DesktopControls(fake_lab(status))
        self.assertEqual(controls.availability(status)[:2], (False, False))

    def test_select_reaches_shared_route_entry(self):
        lab = fake_lab()
        controls = DesktopControls(lab)
        controls.select('right')
        self.finish(controls)
        lab.select_road_direction.assert_called_once_with('right')
        lab.begin_desktop_trial.assert_not_called()

    def test_backend_click_prepares_recording_and_bounded_grant_but_cancel_wins(self):
        for interrupted in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                cfg = load_road_config('configs/north_left_sign_exit.json')
                lab = Lab(Path(tmp), road_follow_mode=True, usb_motion=True, road_config=cfg)
                try:
                    lab.connected = True
                    lab.source = {'kind':'car_usb', 'stationary':True}
                    lab.usb_state = {'phase':'connected', 'xyz':True, 'motion_mux':True}
                    cancel = Event()
                    def granting(document):
                        self.assertEqual(document['scope_seconds'], 55)
                        self.assertEqual(document['max_si'], [cfg.forward_m_s, 0., cfg.normal_yaw_cap_rad_s])
                        self.assertEqual(document['route']['action'], 'left')
                        self.assertEqual(document['frame_max_ms'], 300)
                        self.assertEqual(document['turn_max_si'], [cfg.turn_forward_m_s,0.,cfg.turn_yaw_rad_s])
                        lab.wheels = {'request_ns':1000, 'host_monotonic_ns':1000,
                                      'wheel_cm_s_vendor':[0.,0.,0.,0.]}
                        lab.frames.append({'meta':{'received_ns':1000, 'capture_requested_ns':1000,
                                                  'source':'car_usb', 'stream':lab.stream_tag},
                                           'road_follow':{'state':'TRACK'},
                                           'vision':{'ibvs_features':{'samples':[{'row':124,'center':162.}]}}})
                        if interrupted:
                            cancel.set()
                    with patch.object(lab, 'start_recording') as recording, \
                            patch.object(lab, 'grant', side_effect=granting), \
                            patch.object(lab, 'begin_road_follow', return_value={'armed':True}) as begin, \
                            patch('lab_service.monotonic_ns', return_value=1000):
                        result = lab.begin_desktop_trial(cancel)
                    recording.assert_called_once()
                    self.assertFalse(lab.source['stationary'])
                    if interrupted:
                        begin.assert_not_called()
                        self.assertFalse(result['armed'])
                    else:
                        begin.assert_called_once()
                        self.assertTrue(result['armed'])
                finally:
                    lab.connected = False
                    lab.source = None
                    lab.usb_state = {'phase':'idle'}
                    lab.close()

    def test_real_lab_route_change_revokes_old_scope_and_keeps_tracking_parameters(self):
        config = load_road_config('configs/north_left_sign_exit.json')
        with tempfile.TemporaryDirectory() as tmp:
            lab = Lab(Path(tmp), road_follow_mode=True, usb_motion=True, road_config=config)
            try:
                scope = Scope('software fixture', 'road_follow', monotonic()+10,
                              (.02, 0, .13), (1, -1, -1), .22, 'fixture', ('navigation',))
                lab.motion.grant(scope)
                lab.select_road_direction('left')
                self.assertIs(lab.motion.snapshot()['scope'], scope)
                lab.select_road_direction('right')
                self.assertIsNone(lab.motion.snapshot()['scope'])
                self.assertEqual(lab.road_config.route.outlet, 'south')
                self.assertEqual(lab.reader.road_config.route.action, 'right')
                for field in ('forward_m_s', 'gain_rad_s_per_px', 'target_row_px', 'turn_position_mode'):
                    self.assertEqual(getattr(config, field), getattr(lab.road_config, field))
                lab.motion.grant(scope)
                lab.motion.claim('navigation', expected_scope=scope)
                with self.assertRaisesRegex(ValueError, '运行中'):
                    lab.select_road_direction('left')
                self.assertEqual(lab.road_config.route.action, 'right')
            finally:
                lab.close()

    @unittest.skipUnless(os.name == 'nt', 'Win32 controls')
    def test_native_buttons_and_stop_command(self):
        user = ctypes.windll.user32
        user.GetDlgItem.argtypes = [w.HWND, ctypes.c_int]
        user.GetDlgItem.restype = w.HWND
        user.GetWindowTextW.argtypes = [w.HWND, w.LPWSTR, ctypes.c_int]
        user.SendMessageW.argtypes = [w.HWND, w.UINT, w.WPARAM, w.LPARAM]
        user.SendMessageW.restype = ctypes.c_ssize_t
        lab = fake_lab()
        labels = []
        def ready(hwnd):
            for identity in (101, 102, 103, 104):
                button = user.GetDlgItem(hwnd, identity)
                self.assertTrue(button)
                text = ctypes.create_unicode_buffer(64)
                user.GetWindowTextW(button, text, 64)
                labels.append(text.value)
            user.SendMessageW(hwnd, 0x0111, 102, 0)
        run_desktop(lab, visible=False, close_after_ms=200, on_ready=ready)
        self.assertEqual(labels, ['开始', '停止', '左转 → 北侧', '右转 → 南侧'])
        lab.motion.stop.assert_called_with('OPERATOR_STOP', revoke=True)
        lab.begin_desktop_trial.assert_not_called()


if __name__ == '__main__':
    unittest.main()
