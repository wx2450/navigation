"""Stopped protocol renewal is observation only, with the real RAM loopback."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic_ns
import unittest
from unittest.mock import patch

from lab_service import Lab
from test_lab import until
from test_usb_motion import MotionWire, handshake
from test_road_follow import vision_at
from usb_video import UsbVideoCar, UsbVideoError
from V10_REAL.road_follow import load_road_config


def drive_count(wire):
    return sum(command.startswith(b'DRIVE_XY ') for command in wire.commands)


class StoppedSessionLabTest(unittest.TestCase):
    @contextmanager
    def rig(self):
        with TemporaryDirectory() as root:
            lab = Lab(Path(root), road_follow_mode=True, usb_motion=True,
                      road_config=load_road_config('configs/north_left_sign_exit.json'))
            wire = MotionWire()
            car = handshake(wire)
            lab.source = {'kind':'car_usb', 'port':'virtual', 'pre_rotation_deg':0}
            lab.stream_tag = 'old-camera-stream'
            lab.connected = True
            lab.usb_state = {'phase':'connected','port':'virtual','xyz':True,'motion_mux':True}
            lab.motion.stop('ROAD_STATE_DEADLINE', revoke=True)
            # Match the real precondition: the last STOP must be acknowledged.
            car.stop()
            clients = [car]
            try:
                yield lab, wire, car, clients
            finally:
                for client in reversed(clients):
                    try:
                        client.close()
                    except (RuntimeError, OSError):
                        pass
                lab.close()

    def renew(self, lab, car, stop=None):
        state = lab.motion.snapshot()
        return lab._renew_usb_observation(car, 'virtual', stop or Event(), True,
                                         lab.stream_tag, state['generation'], 'ROAD_STATE_DEADLINE')

    def assert_disarmed(self, lab):
        state = lab.motion.snapshot()
        self.assertIsNone(state['scope'])
        self.assertIsNone(state['owner'])
        self.assertIsNone(state['pending'])

    def test_retired_stop_renews_and_clears_old_evidence_without_drive(self):
        with self.rig() as (lab, wire, car, clients):
            until(car.video_step)
            car.drive_xyz((.01,0.,0.), (1,-1,-1), 240)
            wire.tick += 241
            wire.board.poll()
            self.assertEqual(wire.board.last_stop[0], 'LEASE')
            car.stop()  # STOP-only retired identity acknowledges this.
            old_token, old_tag = car._token, lab.stream_tag
            lab.received.append(1)
            lab.frames.append({'meta':{'stream':old_tag}, 'vision':{}})
            lab.raws.append({'meta':{'stream':old_tag}, 'raw':b'old'})
            lab.wheels = {'wheel_cm_s_vendor':[1.,1.,1.,1.]}
            lab.desktop_pause = {'stream':old_tag, 'evidence':'old pause'}
            lab.road_follow_arm = {'evidence':'old arm'}
            lab.manual_capture_arm = {'evidence':'old manual'}
            before = drive_count(wire)
            with patch.object(lab.motion, 'grant') as grant, patch.object(lab.motion, 'claim') as claim:
                replacement, tag, generation = self.renew(lab, car)
                clients.append(replacement)
                grant.assert_not_called()
                claim.assert_not_called()
            self.assertNotEqual(tag, old_tag)
            self.assertNotEqual(replacement._token, old_token)
            self.assertEqual(lab.stream_tag, tag)
            self.assertEqual(generation, lab.motion.snapshot()['generation'])
            self.assertFalse(lab.connected)  # Only a new delivered image reconnects video.
            self.assertEqual(lab.usb_state['phase'], 'connected')
            self.assertEqual(lab.usb_state['image_max_ms'], 300)
            self.assertFalse(lab.received)
            self.assertFalse(lab.frames)
            self.assertFalse(lab.raws)
            self.assertIsNone(lab.desktop_pause)
            self.assertIsNone(lab.road_follow_arm)
            self.assertIsNone(lab.manual_capture_arm)
            self.assertEqual(tuple(lab.wheels['wheel_cm_s_vendor']), (0.,0.,0.,0.))
            fresh = until(replacement.video_step)
            self.assertTrue(fresh.jpeg.startswith(b'\xff\xd8'))
            with patch.object(lab.reader, 'analyze', return_value=(None, vision_at(162.), {})):
                lab._frame(tag, fresh.jpeg, 'jpg', fresh.received_ns, fresh.camera_id, None, usb_frame=fresh)
                lab.work.join()
            self.assertTrue(lab.connected)
            self.assertEqual(lab.get_frame()['meta']['stream'], tag)
            self.assertEqual(len(lab.frames), 1)
            self.assertFalse(wire.board.receiver.active)
            self.assertEqual(drive_count(wire), before)
            self.assert_disarmed(lab)

    def test_busy_operation_returns_without_waiting_or_rehandshaking(self):
        with self.rig() as (lab, wire, car, _):
            done, results = Event(), []
            def invoke():
                try:
                    results.append(self.renew(lab, car))
                finally:
                    done.set()
            lab.operation.acquire()
            thread = Thread(target=invoke)
            try:
                with patch.object(car, 'renew_stopped_session') as renew:
                    thread.start()
                    self.assertTrue(done.wait(1), 'renewal waited on the disconnect/join lock')
                    renew.assert_not_called()
                self.assertEqual(results, [None])
            finally:
                lab.operation.release()
                thread.join(1)

    def test_changed_generation_or_active_authority_rejects_before_handshake(self):
        with self.rig() as (lab, wire, car, _):
            current = lab.motion.snapshot()
            old_tag = lab.stream_tag
            for changes in ({'scope':object()}, {'owner':'navigation'}, {'pending':{'speeds':(.01,0,0)}},
                            {'generation':current['generation']+1}):
                with self.subTest(changes=tuple(changes)), \
                        patch.object(lab.motion, 'snapshot', return_value={**current, **changes}), \
                        patch.object(car, 'renew_stopped_session') as renew:
                    result = lab._renew_usb_observation(car, 'virtual', Event(), True, old_tag,
                                                        current['generation'], 'ROAD_STATE_DEADLINE')
                    self.assertIsNone(result)
                    renew.assert_not_called()
                    self.assertEqual(lab.stream_tag, old_tag)

    def test_new_handshake_failure_remains_hard_fault_and_disarmed(self):
        with self.rig() as (lab, wire, car, _):
            before = drive_count(wire)
            with patch.object(car, 'renew_stopped_session', side_effect=UsbVideoError('fixture HELLO failed')), \
                    patch.object(lab.motion, 'grant') as grant:
                with self.assertRaisesRegex(UsbVideoError, 'HELLO failed'):
                    self.renew(lab, car)
                grant.assert_not_called()
            self.assertFalse(lab.connected)
            self.assertIsNone(lab.stream_tag)
            self.assertEqual(lab.motion.snapshot()['reason'], 'USB_FAULT')
            self.assertEqual(drive_count(wire), before)
            self.assert_disarmed(lab)

    def test_new_status_failure_is_not_swallowed_as_another_renewal(self):
        with self.rig() as (lab, wire, car, _):
            before = drive_count(wire)
            with patch.object(lab, '_wheel_feedback', side_effect=UsbVideoError('USB 控制回执超时')) as feedback, \
                    patch.object(lab.motion, 'grant') as grant:
                with self.assertRaisesRegex(UsbVideoError, 'USB 控制回执超时'):
                    self.renew(lab, car)
                feedback.assert_called_once()
                grant.assert_not_called()
            self.assertFalse(lab.connected)
            self.assertIsNone(lab.stream_tag)
            self.assertEqual(lab.motion.snapshot()['reason'], 'USB_FAULT')
            self.assertEqual(drive_count(wire), before)
            self.assert_disarmed(lab)

    def test_operator_stop_during_handshake_gets_new_token_ack_and_never_runs(self):
        with self.rig() as (lab, wire, car, clients):
            old_generation = lab.motion.snapshot()['generation']
            old_token = car._token
            original = UsbVideoCar.require_motion_profile
            def stop_during_capability(replacement, frame_max_ms=200):
                result = original(replacement, frame_max_ms)
                lab.motion.stop('DESKTOP_PAUSE', revoke=True)
                return result
            with patch.object(UsbVideoCar, 'require_motion_profile', stop_during_capability), \
                    patch.object(lab.motion, 'grant') as grant:
                replacement, _, generation = self.renew(lab, car)
                clients.append(replacement)
                grant.assert_not_called()
            self.assertGreater(generation, old_generation)
            self.assertNotEqual(replacement._token, old_token)
            stop_events = [r for r in lab.events if r.get('event') == 'stop_acknowledged']
            self.assertEqual(stop_events[-1]['generation'], generation)
            self.assertEqual(stop_events[-1]['reason'], 'DESKTOP_PAUSE')
            self.assertTrue(any(c.startswith(('STOP '+replacement._token+' ').encode()) for c in wire.commands))
            self.assertEqual(drive_count(wire), 0)
            self.assertFalse(wire.board.receiver.active)
            self.assert_disarmed(lab)

    def test_worker_renews_after_deadline_stop_before_old_status(self):
        with self.rig() as (lab, wire, car, _):
            until(car.video_step)
            car.drive_xyz((.01,0.,0.), (1,-1,-1), 52)
            wire.tick += 60
            wire.board.poll()
            self.assertEqual(wire.board.last_stop[0], 'LEASE')
            old_tag, old_token = lab.stream_tag, car._token
            previous = lab.motion.snapshot()
            lab.motion.stop('ROAD_STATE_DEADLINE', revoke=True)
            lab.received.append(monotonic_ns())
            stop, delivered = Event(), []
            real_open, real_frame = lab._open_stopped_usb, lab._frame
            commands_start, before_drives = len(wire.commands), drive_count(wire)
            def opened(port, stop_event, xyz, tag=None, *, existing_car=None):
                if existing_car is None:
                    return car, {'event':'stop_acknowledged','reason':previous['reason'],
                                 'generation':previous['generation'],'request_id':None,
                                 'wire_send_started_ns':monotonic_ns()}
                return real_open(port, stop_event, xyz, tag, existing_car=existing_car)
            def published(tag, data, *args, **kwargs):
                identity = real_frame(tag, data, *args, **kwargs)
                delivered.append((tag, data[:2], identity))
                stop.set()
                return identity
            with patch.object(lab, '_open_stopped_usb', side_effect=opened), \
                    patch.object(lab, '_frame', side_effect=published), \
                    patch.object(lab.reader, 'analyze', return_value=(None, vision_at(162.), {})), \
                    patch.object(lab.motion, 'grant') as grant:
                lab._usb('virtual', stop, True, old_tag)
                lab.work.join()
                grant.assert_not_called()
            self.assertEqual(len(delivered), 1)
            self.assertNotEqual(delivered[0][0], old_tag)
            self.assertEqual(delivered[0][1], b'\xff\xd8')
            commands = wire.commands[commands_start:]
            self.assertTrue(commands[0].startswith(('STOP '+old_token+' ').encode()))
            hello_index = next(i for i,c in enumerate(commands) if c.startswith(b'HELLO '))
            status_index = next(i for i,c in enumerate(commands) if c.startswith(b'STATUS '))
            self.assertLess(hello_index, status_index)
            new_token = commands[hello_index].split()[1]
            self.assertNotEqual(new_token.decode(), old_token)
            self.assertTrue(commands[status_index].startswith(b'STATUS '+new_token+b' '))
            self.assertFalse(any(c.startswith(('STATUS '+old_token+' ').encode()) for c in commands))
            self.assertTrue(any(r.get('event') == 'usb_observation_session_renewed' for r in lab.events))
            self.assertFalse(any(r.get('event') == 'usb_fault' for r in lab.events))
            self.assertEqual(drive_count(wire), before_drives)
            self.assert_disarmed(lab)
