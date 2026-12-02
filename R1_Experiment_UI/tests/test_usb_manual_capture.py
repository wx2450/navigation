"""USB keyboard capture safety over the exact existing RAM board in memory.

No physical serial device is opened. Camera packets, command consumption and
STOP acknowledgements travel through the real UsbVideoCar/RAM protocol path.
"""

from contextlib import contextmanager
from dataclasses import replace
from tempfile import TemporaryDirectory
from time import monotonic, monotonic_ns, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_lab import dispatch, until
from test_road_follow import vision_at
from test_usb_motion import MotionWire
from lab_service import Lab
from motion import Authority, Scope, USB_MANUAL_CAPTURE_PHASE
from usb_video import UsbVideoCar, UsbVideoError
from V10_REAL.road_follow import DEFAULT_ROAD_CONFIG


class KeyboardWire(MotionWire):
    def __init__(self, *, freeze_after_drive=False):
        super().__init__(clock=SimpleNamespace(ticks_ms=lambda: monotonic_ns()//1_000_000,
                                              ticks_diff=lambda a, b: a-b))
        self.freeze_after_drive = freeze_after_drive

    def write(self, data):
        result = super().write(data)
        if data.startswith(b'DRIVE_XY ') and self.freeze_after_drive:
            # Freeze exactly after the consumed JPEG's first DRIVE. Keyboard
            # ticks must not create a second board command from that same image.
            self.camera_available = False
        return result


def drives(wire):
    return [line for line in wire.commands if line.startswith(b'DRIVE_XY ')]


def grant_document(**overrides):
    return {'phase': USB_MANUAL_CAPTURE_PHASE, 'scope_seconds': 3., 'max_action_seconds': .22,
            'max_si': [.02, 0., .13], 'axis_signs': [1, -1, -1],
            'area': 'in-memory USB protocol loopback', 'evidence': 'software fixture only',
            'stopping_evidence': 'software STOP acknowledgement only',
            'frame_max_ms': 100, 'monitor_present': True, 'physical_stop_verified': True,
            'clearance_verified': True, 'explicit_approval': True,
            'direction_mapping_reviewed': True, 'manual_turn_direction': 'left',
            'manual_hold_seconds': 1., **overrides}


@contextmanager
def keyboard_lab(*, freeze_after_drive=False, grant=True, grant_overrides=None, frame_max_ms=100,
                 manual_permit=None):
    first = KeyboardWire(freeze_after_drive=freeze_after_drive)
    second = KeyboardWire()
    wires = iter((first, second))
    with TemporaryDirectory() as folder:
        config = replace(DEFAULT_ROAD_CONFIG, frame_max_ms=frame_max_ms)
        lab = Lab(folder, car_rotation_deg=0, usb_manual_capture=True, road_config=config,
                  manual_permit=manual_permit)
        with (patch.object(lab.hardware, 'acquire'),
              patch.object(lab, 'devices', return_value=[{'com': 'virtual'}]),
              patch.object(lab.reader, 'analyze', return_value=(None, vision_at(162.), {})),
              patch('lab_service.UsbVideoCar', side_effect=lambda port: UsbVideoCar(port, transport=next(wires)))):
            try:
                connection = lab.connect(usb_video=True, site_confirmed=True, motors_isolated=False)
                until(lambda: lab.usb_state.get('motion_mux') and lab.get_frame())
                lab.start_recording({'name': 'keyboard_capture_loopback', 'data_origin': 'software_loopback'})
                if grant:
                    lab.grant(grant_document(**{'frame_max_ms': frame_max_ms, **(grant_overrides or {})}))
                    granted_ns = monotonic_ns()
                    until(lambda: lab.wheels and lab.wheels['host_monotonic_ns'] >= granted_ns and
                          not any(lab.wheels['wheel_cm_s_vendor']))
                yield lab, first, second, connection
            finally:
                lab.close()


def key_tick(lab, token, speeds=(0., 0., .06), duration=.22):
    return dispatch(lab, 'motion', {'token': token, 'speeds': speeds, 'duration': duration,
                                    'input_source': 'keyboard', 'keys': ['ArrowLeft']})


def hold_until(lab, token, predicate, timeout=.8):
    deadline = monotonic()+timeout
    while monotonic() < deadline:
        if predicate():
            return
        try:
            key_tick(lab, token)
        except ValueError:
            # A wire lease with <40 ms remaining can safely STOP just before
            # scope expiry. Once that clears the arm, the stale tick is rejected;
            # observe the requested final state rather than retrying old input.
            until(predicate, timeout=max(.01, deadline-monotonic()))
            return
        sleep(.04)
    raise AssertionError('Keyboard loopback condition did not occur')


class UsbManualCaptureTest(unittest.TestCase):
    def test_first_fragment_timeout_stops_and_recovers_without_losing_human_control(self):
        with keyboard_lab(frame_max_ms=200) as (lab, wire, _, _):
            original = UsbVideoCar.video_step
            injected = []
            def first_fragment_deadline(car):
                if not injected and len(drives(wire)) >= 1:
                    stage = car.in_flight_image()['stage']
                    if stage == 'waiting_first_fragment':
                        injected.append(monotonic_ns())
                        raise UsbVideoError('USB 图像分片超时')
                    if stage == 'idle':
                        # Hold the first reply for one step, then inject the
                        # deadline. No synchronous camera sleep or new device.
                        with patch.object(car, '_poll_reply', return_value=None):
                            return original(car)
                return original(car)
            with patch.object(UsbVideoCar, 'video_step', first_fragment_deadline):
                token = dispatch(lab, 'claim', {'owner':'manual'})['control_token']
                hold_until(lab, token, lambda: bool(injected) and len(drives(wire)) >= 3)
                events = lab.recent_events()
                waits = [row for row in events if row.get('event') == 'stop_requested' and row.get('manual_image_wait')]
                self.assertTrue(waits)
                self.assertEqual(lab.motion.snapshot()['owner'], 'manual')
                self.assertEqual(lab.usb_state['phase'], 'connected')
                replies = [row for row in events if row.get('event') == 'drive_acknowledged']
                self.assertEqual(len(replies), len({row['visual_frame_id'] for row in replies}))
                self.assertTrue(any(row['visual_freshness_start_ns'] > waits[0]['host_monotonic_ns'] for row in replies))
                dispatch(lab, 'stop', {})

    def test_left_scope_accepts_yaw_only_but_rejects_navigation_and_unapproved_axes(self):
        with keyboard_lab() as (lab, wire, _, _):
            for owner in ('navigation', 'codex'):
                with self.subTest(owner=owner), self.assertRaises(ValueError):
                    dispatch(lab, 'claim', {'owner': owner})
            token = dispatch(lab, 'claim', {'owner': 'manual'})['control_token']
            for speeds in ((-.005, 0., 0.), (0., .001, 0.), (0., 0., -.04)):
                with self.subTest(speeds=speeds), self.assertRaises(ValueError):
                    key_tick(lab, token, speeds)
            with self.assertRaises(ValueError):
                key_tick(lab, token, duration=.23)
            hold_until(lab, token, lambda: len(drives(wire)) >= 2)
            acknowledgements = [row for row in lab.recent_events() if row.get('event') == 'drive_acknowledged']
            self.assertTrue(acknowledgements)
            identities = [row['visual_frame_id'] for row in acknowledgements]
            self.assertEqual(len(identities), len(set(identities)))
            self.assertTrue(all(tuple(row['si']) == (0., 0., .06) and row['command_source'] == 'manual'
                                for row in acknowledgements))
            self.assertTrue(all(float(line.split()[3]) == 0 and float(line.split()[4]) == 0
                                for line in drives(wire)))
            dispatch(lab, 'stop', {})

    def test_repeated_keyboard_ticks_do_not_reuse_frames_or_survive_hard_video_fault(self):
        for frame_max_ms in (100, 200):
            with self.subTest(frame_max_ms=frame_max_ms), keyboard_lab(
                    freeze_after_drive=True, frame_max_ms=frame_max_ms) as (lab, wire, _, _):
                if frame_max_ms == 200:
                    # The existing wider mode requires an explicit matching
                    # scope document; no real scope is granted by this fixture.
                    missing_frame_limit = grant_document()
                    missing_frame_limit.pop('frame_max_ms')
                    for document in (grant_document(frame_max_ms=100), missing_frame_limit):
                        with self.assertRaises(ValueError):
                            lab.grant(document)
                token = dispatch(lab, 'claim', {'owner': 'manual'})['control_token']
                key_tick(lab, token)
                until(lambda: len(drives(wire)) == 1)
                until(lambda: any(row.get('event') == 'drive_acknowledged' for row in lab.recent_events()))
                self.assertTrue(lab.motion.pause_manual_for_image(token))
                until(lambda: any(row.get('event') == 'stop_acknowledged' and
                                 row.get('reason') == 'VISION_NOT_FRESH'
                                 for row in lab.recent_events()))
                self.assertEqual(len(drives(wire)), 1)
                paused = lab.motion.snapshot()
                self.assertIsNotNone(paused['scope'])
                self.assertEqual(paused['owner'], 'manual')
                self.assertTrue(paused['manual_intent']['image_paused'])
                self.assertIsNone(paused['pending'])
                self.assertFalse(wire.board.receiver.active)
                # Inject a true input-side 250 ms outage separately from the
                # recoverable frame-budget pause. No newer publication may hide
                # that injected fault; the normal Lab fault guard must revoke.
                with patch.object(lab, '_frame', return_value=None):
                    with lab.lock:
                        lab.received.clear()
                        lab.received.append(monotonic_ns()-251_000_000)
                    lab.changes.set()
                    hold_until(lab, token, lambda: lab.motion.snapshot()['scope'] is None)
                state = lab.motion.snapshot()
                self.assertIsNone(state['manual_intent'])
                self.assertIsNone(state['pending'])
                self.assertEqual(state['reason'], 'VIDEO_NOT_FRESH')
                self.assertEqual(len(drives(wire)), 1)
                self.assertFalse(wire.board.receiver.active)

    def test_soft_image_pause_needs_both_post_pause_keys_and_a_new_requested_frame(self):
        for press_after_pause in (False, True):
            with self.subTest(press_after_pause=press_after_pause), keyboard_lab(
                    frame_max_ms=200, freeze_after_drive=True) as (lab, wire, _, _):
                token = dispatch(lab, 'claim', {'owner': 'manual'})['control_token']
                hold_until(lab, token, lambda: len(drives(wire)) == 1, timeout=1.5)
                until(lambda: any(row.get('event') == 'drive_acknowledged' for row in lab.recent_events()))
                # Exercise the production transition over the real RAM wire;
                # its automatic stale selection is tested with a virtual clock below.
                self.assertTrue(lab.motion.pause_manual_for_image(token))
                paused = lab.motion.snapshot()
                pause_ns = paused['manual_intent']['pause_ns']
                self.assertIsNotNone(paused['scope'])
                self.assertEqual(paused['owner'], 'manual')
                self.assertEqual(lab.manual_capture_arm['token'], token)
                self.assertEqual(len(drives(wire)), 1)
                self.assertIsNone(paused['pending'])
                until(lambda: any(row.get('event') == 'stop_acknowledged' and
                                 row.get('reason') == 'VISION_NOT_FRESH' for row in lab.recent_events()))
                self.assertFalse(wire.board.receiver.active)
                wire.camera_available = True
                wire.freeze_after_drive = False
                if press_after_pause:
                    key_tick(lab, token)
                    hold_until(lab, token, lambda: len(drives(wire)) >= 2)
                    resumed = until(lambda: next((row for row in reversed(lab.recent_events())
                        if row.get('event') == 'drive_acknowledged' and row.get('visual_freshness_start_ns', 0) > pause_ns), None))
                    acknowledgements = [row for row in lab.recent_events() if row.get('event') == 'drive_acknowledged']
                    self.assertEqual(len({row['visual_frame_id'] for row in acknowledgements}), len(acknowledgements))
                    self.assertGreater(resumed['visual_freshness_start_ns'], pause_ns)
                    dispatch(lab, 'stop', {})
                else:
                    until(lambda: lab.get_frame() and lab.get_frame()['meta'].get('capture_requested_ns', 0) > pause_ns)
                    until(lambda: lab.motion.snapshot()['manual_intent'] is None)
                    self.assertEqual(len(drives(wire)), 1)
                    self.assertEqual(lab.motion.snapshot()['reason'], 'MANUAL_KEYS_EXPIRED')
                    self.assertEqual(lab.usb_state['phase'], 'connected')
                    self.assertEqual(lab.record.status()['state'], 'recording')

    def test_stale_frame_guard_soft_pauses_but_key_expiry_still_revokes(self):
        events = []
        authority = Authority(lambda kind, row: events.append((kind, row)), road_frame_max_ns=200_000_000)
        scope = Scope('virtual clock fixture', USB_MANUAL_CAPTURE_PHASE, monotonic()+3,
                      (.02, 0., .13), (1, -1, -1), .22, 'memory', ('manual',),
                      manual_turn_direction='left', manual_hold_seconds=1.)
        authority.grant(scope)
        token = authority.claim('manual')
        authority.submit_manual_intent(token, (0., 0., .05), .22)
        stamp = monotonic_ns()
        frame = {'received_ns': stamp, 'capture_requested_ns': stamp, 'source': 'car_usb',
                 'stream': 'clock-fixture', 'frame_id': 1}
        authority.command(token, (0., 0., .05), .22, visual_frame=frame)
        pending = authority.snapshot()['pending']
        self.assertTrue(authority.road_dispatch(pending))
        generation = authority.snapshot()['generation']
        authority.road_written(generation)
        authority.road_acknowledged(generation)
        with patch('motion.monotonic_ns', return_value=stamp+201_000_000):
            paused = authority.snapshot()
        self.assertEqual(paused['reason'], 'VISION_NOT_FRESH')
        self.assertIs(paused['scope'], scope)
        self.assertEqual(paused['owner'], 'manual')
        self.assertTrue(paused['manual_intent']['image_paused'])
        self.assertIsNone(paused['pending'])
        self.assertTrue(any(row.get('manual_image_wait') for kind, row in events if kind == 'control'))
        with patch('motion.monotonic_ns', return_value=stamp+226_000_000):
            expired = authority.snapshot()
        self.assertEqual(expired['reason'], 'MANUAL_KEYS_EXPIRED')
        self.assertIsNone(expired['scope'])
        self.assertIsNone(expired['manual_intent'])

    def test_preapproved_policy_is_idle_until_user_explicitly_enables_it(self):
        for has_policy in (False, True):
            policy = grant_document() if has_policy else None
            with self.subTest(has_policy=has_policy), keyboard_lab(grant=False, manual_permit=policy) as (lab, wire, _, _):
                sleep(.12)
                self.assertIsNone(lab.motion.snapshot()['scope'])
                self.assertIsNone(lab.motion.snapshot()['manual_intent'])
                self.assertEqual(drives(wire), [])
                if not has_policy:
                    with self.assertRaises(ValueError):
                        dispatch(lab, 'manual-enable', {})
                    continue
                dispatch(lab, 'manual-enable', {})
                self.assertIsNotNone(lab.motion.snapshot()['scope'])
                self.assertIsNone(lab.motion.snapshot()['owner'])
                self.assertEqual(drives(wire), [])
                token = dispatch(lab, 'claim', {'owner': 'manual'})['control_token']
                key_tick(lab, token)
                until(lambda: drives(wire))
                dispatch(lab, 'stop', {})

    def test_both_direction_and_reverse_require_the_matching_manual_policy(self):
        with keyboard_lab(grant_overrides={'manual_turn_direction': 'both', 'manual_allow_reverse': True}) as (lab, wire, _, _):
            token = dispatch(lab, 'claim', {'owner': 'manual'})['control_token']
            for speeds in ((0., 0., .05), (0., 0., -.05), (-.006, 0., 0.)):
                key_tick(lab, token, speeds=speeds)
                until(lambda: any(row.get('event') == 'drive_acknowledged' and tuple(row['si']) == speeds
                                  for row in lab.recent_events()))
            dispatch(lab, 'stop', {})

    def test_user_pauses_and_resumes_recording_then_save_stops_motion(self):
        with keyboard_lab() as (lab, wire, _, _):
            token = dispatch(lab, 'claim', {'owner': 'manual'})['control_token']
            key_tick(lab, token)
            until(lambda: drives(wire))
            dispatch(lab, 'record-pause', {})
            self.assertEqual(lab.record.status()['state'], 'paused')
            previous = len(drives(wire))
            hold_until(lab, token, lambda: len(drives(wire)) > previous)
            self.assertIsNotNone(lab.motion.snapshot()['scope'])
            dispatch(lab, 'record-resume', {})
            self.assertEqual(lab.record.status()['state'], 'recording')
            key_tick(lab, token)
            saved = dispatch(lab, 'record-stop', {})
            self.assertIn('path', saved)
            self.assertEqual(lab.record.status()['state'], 'idle')
            self.assertIsNone(lab.motion.snapshot()['scope'])
            self.assertIsNone(lab.motion.snapshot()['manual_intent'])
            self.assertFalse(wire.board.receiver.active)

    def test_missing_keyboard_heartbeat_stops_even_with_healthy_new_jpegs(self):
        with keyboard_lab() as (lab, wire, _, _):
            token = dispatch(lab, 'claim', {'owner': 'manual'})['control_token']
            key_tick(lab, token, duration=.12)
            until(lambda: drives(wire))
            until(lambda: lab.motion.snapshot()['scope'] is None)
            until(lambda: not wire.board.receiver.active)
            state = lab.motion.snapshot()
            self.assertEqual(state['reason'], 'MANUAL_KEYS_EXPIRED')
            self.assertIsNone(state['manual_intent'])
            self.assertIsNone(state['pending'])
            self.assertEqual(lab.usb_state['phase'], 'connected')
            self.assertTrue(lab.get_frame())
            self.assertEqual(lab.record.status()['state'], 'recording')
            stopped_count = len(drives(wire))
            sleep(.10)
            self.assertEqual(len(drives(wire)), stopped_count)

    def test_release_and_stop_clear_intent_and_old_token_cannot_restart(self):
        for operation in ('release', 'stop'):
            with self.subTest(operation=operation), keyboard_lab() as (lab, wire, _, _):
                token = dispatch(lab, 'claim', {'owner': 'manual'})['control_token']
                key_tick(lab, token)
                until(lambda: drives(wire))
                dispatch(lab, operation, {'token': token} if operation == 'release' else {})
                until(lambda: not wire.board.receiver.active)
                stopped_count = len(drives(wire))
                self.assertIsNone(lab.motion.snapshot()['manual_intent'])
                self.assertIsNone(lab.motion.snapshot()['pending'])
                with self.assertRaises(ValueError):
                    key_tick(lab, token)
                sleep(.12)
                self.assertEqual(len(drives(wire)), stopped_count)

    def test_release_keeps_scope_idle_feedback_fresh_then_reclaim_starts_a_new_hold(self):
        with keyboard_lab() as (lab, wire, _, _):
            token = dispatch(lab, 'claim', {'owner': 'manual'})['control_token']
            key_tick(lab, token, speeds=(.008, 0., 0.))
            until(lambda: drives(wire))
            dispatch(lab, 'release', {'token': token})
            released_ns = monotonic_ns()
            until(lambda: not wire.board.receiver.active)
            self.assertIsNotNone(lab.motion.snapshot()['scope'])
            stopped_count = len(drives(wire))
            sleep(.30)
            until(lambda: lab.wheels and lab.wheels['host_monotonic_ns'] > released_ns and
                  monotonic_ns()-lab.wheels['host_monotonic_ns'] <= 250_000_000 and
                  not any(lab.wheels['wheel_cm_s_vendor']))
            self.assertEqual(len(drives(wire)), stopped_count)
            self.assertIsNone(lab.motion.snapshot()['manual_intent'])
            with self.assertRaises(ValueError):
                key_tick(lab, token)
            next_token = dispatch(lab, 'claim', {'owner': 'manual'})['control_token']
            self.assertNotEqual(token, next_token)
            key_tick(lab, next_token)
            until(lambda: len(drives(wire)) > stopped_count)
            last = drives(wire)[-1].split()
            self.assertEqual((float(last[3]), float(last[4])), (0., 0.))
            self.assertLess(float(last[5]), 0.)
            dispatch(lab, 'stop', {})

    def test_recording_fault_stops_and_clears_the_key_intent(self):
        for started in (False, True):
            with self.subTest(started=started), keyboard_lab() as (lab, wire, _, _):
                token = dispatch(lab, 'claim', {'owner': 'manual'})['control_token']
                if started:
                    key_tick(lab, token)
                    until(lambda: drives(wire))
                with lab.record.lock:
                    lab.record.job['error'] = 'injected writer failure'
                until(lambda: lab.motion.snapshot()['scope'] is None)
                until(lambda: not wire.board.receiver.active)
                state = lab.motion.snapshot()
                self.assertIsNone(state['manual_intent'])
                self.assertIsNone(state['pending'])
                with self.assertRaises(ValueError):
                    key_tick(lab, token)
                if not started:
                    self.assertEqual(drives(wire), [])

    def test_scope_expiry_stops_even_while_keyboard_ticks_continue(self):
        with keyboard_lab(grant_overrides={'scope_seconds': .35, 'manual_hold_seconds': .35}) as (lab, wire, _, _):
            token = dispatch(lab, 'claim', {'owner': 'manual'})['control_token']
            key_tick(lab, token)
            until(lambda: drives(wire))
            hold_until(lab, token, lambda: lab.motion.snapshot()['scope'] is None)
            until(lambda: not wire.board.receiver.active)
            self.assertIsNone(lab.motion.snapshot()['manual_intent'])
            self.assertIsNone(lab.motion.snapshot()['pending'])

    def test_usb_fault_and_reconnect_never_restore_scope_or_old_key_intent(self):
        with keyboard_lab() as (lab, first, second, old):
            token = dispatch(lab, 'claim', {'owner': 'manual'})['control_token']
            key_tick(lab, token)
            until(lambda: drives(first))
            first.disconnected = True
            until(lambda: lab.usb_state['phase'] == 'fault' and lab.get_frame() is None)
            state = lab.motion.snapshot()
            self.assertIsNone(state['manual_intent'])
            self.assertIsNone(state['pending'])
            self.assertIsNone(state['scope'])
            self.assertEqual(lab.record.status()['state'], 'recording')
            new = lab.connect(usb_video=True, site_confirmed=True, motors_isolated=False)
            fresh = until(lab.get_frame)
            self.assertNotEqual(old['stream'], new['stream'])
            self.assertEqual(fresh['meta']['stream'], new['stream'])
            self.assertIsNone(lab.motion.snapshot()['scope'])
            self.assertIsNone(lab.motion.snapshot()['manual_intent'])
            with self.assertRaises(ValueError):
                key_tick(lab, token)
            sleep(.12)
            self.assertEqual(drives(second), [])


if __name__ == '__main__':
    unittest.main()
