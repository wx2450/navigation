"""Exercise the exact generated RAM motion program and the shared Lab owner."""

from dataclasses import asdict, replace
from hashlib import sha256
from tempfile import TemporaryDirectory
from time import monotonic_ns
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_lab import until
from test_road_follow import vision_at
from test_usb_video_lab import Wire, board_definitions
from lab_service import Lab
from ram_loader import usb_video_source
from usb_video import UsbVideoCar, UsbVideoError
from V10_REAL.road_follow import DEFAULT_ROAD_CONFIG


def motion_board():
    values = {}
    text = usb_video_source(motion=True).rsplit('\nrun_usb_motion()', 1)[0]
    exec(compile(text, '<USB motion RAM>', 'exec'), values)
    return values


class MotionWire(Wire):
    def __init__(self, *, clock=None):
        names = motion_board()
        super().__init__(names)
        self.tick = 1000
        self.camera_available = True
        self.snapshots = 0
        self.images_requested_before_drive = 0
        self.clock = clock or SimpleNamespace(ticks_ms=lambda:self.tick, ticks_diff=lambda a,b:a-b)
        self.board = names['UsbMotion'](self.drive, self, self.clock, self.snapshot, lambda:self.camera_available)

    def snapshot(self):
        self.snapshots += 1
        return super().snapshot()

    def read(self, size):
        self.board.poll()
        return super().read(size)

    def write(self, data):
        if (data.startswith(b'IMGNEXT ') and self.board.receiver.active and
                self.board.jpeg is None and self.board.delivered is not None):
            self.images_requested_before_drive += 1
        return super().write(data)


def handshake(wire):
    car = UsbVideoCar('virtual', transport=wire)
    car.stop()
    car.enable_xyz()
    car.enable_video()
    car.require_motion_profile()
    return car


class UsbMotionTest(unittest.TestCase):
    def test_stationary_bytes_unchanged_and_motion_requires_the_profile(self):
        expected = 'cb941c7c22466b88a70c3ee93efb1230d9508aed4a4a8ff930e523d57aa65dbc'
        self.assertEqual(sha256(usb_video_source().encode('utf-8')).hexdigest(), expected)
        wire = Wire(board_definitions())
        car = UsbVideoCar('virtual', transport=wire)
        car.enable_xyz()
        car.enable_video()
        with self.assertRaises(UsbVideoError):
            car.require_motion_profile()
        with self.assertRaises(UsbVideoError):
            car.close()
        self.assertFalse(wire.board.receiver.active)

    def test_three_axis_mapping_and_another_frame_while_drive_is_active(self):
        wire = MotionWire()
        with handshake(wire) as car:
            first = until(car.video_step)
            vendor = car.drive_xyz((.012, .007, .06), (1, -1, -1), 240)
            self.assertTrue(wire.board.receiver.active)
            self.assertAlmostEqual(wire.drive.history[-1][0], vendor[0], places=4)
            self.assertAlmostEqual(wire.drive.history[-1][1], vendor[1], places=4)
            self.assertAlmostEqual(wire.drive.history[-1][2], vendor[2], places=4)
            self.assertLess(vendor[0], 0)
            self.assertGreater(vendor[1], 0)
            self.assertLess(vendor[2], 0)
            drive = wire.board.receiver.updated
            second = until(car.video_step)
            self.assertEqual(second.camera_id, first.camera_id + 1)
            self.assertTrue(car.motion_diagnostics()['active'])
            self.assertEqual(wire.board.receiver.updated, drive)
            car.drive_xyz((.012, 0., -.06), (1, -1, -1), 240)
            self.assertEqual(wire.drive.history[-1][0], 0)
            self.assertGreater(wire.drive.history[-1][2], 0)
            car.stop()
            self.assertEqual(car.motion_diagnostics()['reason'], 'STOP')

    def test_stop_preempts_pending_capture_that_is_not_ready(self):
        wire = MotionWire()
        with handshake(wire) as car:
            until(car.video_step)
            car.drive_xyz((.01, 0., 0.), (1,-1,-1), 240)
            wire.camera_available = False
            snapshots = wire.snapshots
            self.assertIsNone(car.video_step())
            self.assertIsNotNone(wire.board.pending_image)
            observed = car.in_flight_image()
            self.assertEqual(observed['stage'], 'waiting_first_fragment')
            self.assertEqual(observed['pending_sequence'], wire.board.pending_image[0])
            self.assertEqual(observed['jpeg_bytes_received'], 0)
            self.assertIsNotNone(observed['first_request_ns'])
            car.stop()
            self.assertEqual(car.in_flight_image()['stage'], 'idle')
            self.assertEqual(car.motion_diagnostics()['reason'], 'STOP')
            self.assertIsNone(wire.board.pending_image)
            self.assertEqual(wire.snapshots, snapshots)

    def test_double_buffer_drain_yields_to_the_motion_deadline(self):
        wire = MotionWire()
        car = handshake(wire)
        until(car.video_step)
        wire.tick += 100  # Image deadline remains earlier than the 240ms DRIVE lease.
        car.drive_xyz((.01, 0., 0.), (1,-1,-1), 240)
        wire.board.keep_camera_running = True
        before = wire.snapshots
        wire.board.poll()
        self.assertEqual(wire.snapshots, before+1)
        wire.tick += 180
        wire.board.poll()
        self.assertEqual(wire.snapshots, before+1)
        self.assertTrue(wire.board.receiver.active)
        wire.tick += 20
        wire.board.poll()
        self.assertEqual(wire.board.last_stop[0], 'IMAGE')
        self.assertFalse(wire.board.receiver.active)

    def test_expiry_without_host_bytes_invalidates_the_session(self):
        wire = MotionWire()
        car = handshake(wire)
        until(car.video_step)
        car.drive_xyz((.01, 0., 0.), (1,-1,-1), 100)
        old_cmd = wire.commands[-1]
        wire.tick += 99
        wire.board.poll()
        self.assertTrue(wire.board.receiver.active)
        wire.tick += 1
        wire.board.poll()
        self.assertFalse(wire.board.receiver.active)
        self.assertIsNone(wire.board.receiver.session)
        reconnected = handshake(wire)
        result = reconnected.motion_diagnostics()
        self.assertEqual((result['reason'],result['age_from_drive_ms'],result['lease_ms']), ('LEASE',100,100))
        self.assertFalse(result['active'])
        wire.write(old_cmd)
        self.assertFalse(wire.board.receiver.active)
        self.assertIsNone(wire.board.receiver.session)
        with self.assertRaises(UsbVideoError):
            reconnected.close()

    def test_expired_session_acknowledges_only_stop_without_reviving_motion(self):
        for reason, ttl, elapsed in (('IMAGE', 240, 201), ('LEASE', 100, 100)):
            with self.subTest(reason=reason):
                wire = MotionWire()
                car = handshake(wire)
                until(car.video_step)
                if reason == 'IMAGE':
                    wire.tick += 100  # 301ms image age, only 201ms of the unchanged lease.
                car.drive_xyz((.02, 0., 0.), (1,-1,-1), ttl)
                old_drive = wire.commands[-1]
                wire.tick += elapsed
                wire.board.poll()
                self.assertEqual(wire.board.last_stop[0], reason)
                self.assertIsNone(wire.board.receiver.session)
                self.assertFalse(wire.board.enabled)
                car.stop()  # Previously timed out after the same expiry.
                self.assertFalse(wire.board.receiver.active)
                self.assertIsNone(wire.board.receiver.session)
                self.assertFalse(wire.board.enabled)
                self.assertEqual(wire.board.last_stop[0], reason)
                wire.write(old_drive)
                wire.board.poll()
                self.assertFalse(wire.board.receiver.active)
                self.assertIsNone(wire.board.receiver.session)
                renewed = handshake(wire)
                self.assertIsNone(wire.board.retired_stop)
                self.assertEqual(renewed.motion_diagnostics()['reason'], reason)
                renewed.close()

    def test_stop_that_arrives_on_the_expiring_poll_is_acknowledged(self):
        wire = MotionWire()
        car = handshake(wire)
        until(car.video_step)
        wire.tick += 100
        car.drive_xyz((.02, 0., 0.), (1,-1,-1), 240)
        wire.tick += 201
        car.stop()  # Guard expires while the host is already waiting for STOP.
        self.assertFalse(wire.board.receiver.active)
        self.assertIsNone(wire.board.receiver.session)
        self.assertEqual(wire.board.last_stop[0], 'IMAGE')
        car.close()

    def test_retired_session_protocol_error_cannot_pollute_stop_framing(self):
        from contextlib import redirect_stdout
        from io import StringIO
        wire = MotionWire()
        car = handshake(wire)
        until(car.video_step)
        wire.tick += 100
        car.drive_xyz((.02, 0., 0.), (1,-1,-1), 240)
        stale = wire.commands[-1]
        wire.tick += 201
        wire.board.poll()
        text = StringIO()
        with redirect_stdout(text):
            wire.write(stale)
            wire.board.poll()
        self.assertEqual(text.getvalue(), '')
        self.assertEqual(wire.board.last_protocol_error[0], 'ValueError')
        car.stop()
        self.assertFalse(wire.board.receiver.active)
        self.assertIsNone(wire.board.receiver.session)
        car.close()

    def test_starved_images_end_motion_even_if_status_keeps_arriving(self):
        wire = MotionWire()
        car = handshake(wire)
        until(car.video_step)
        wire.tick += 100
        car.drive_xyz((.01, 0., 0.), (1,-1,-1), 240)
        wire.camera_available = False
        self.assertIsNone(car.video_step())
        snapshots = wire.snapshots
        for _ in range(4):
            wire.tick += 40
            self.assertTrue(car.motion_diagnostics()['active'])
        wire.tick += 40
        wire.board.poll()
        self.assertEqual(wire.snapshots, snapshots)
        self.assertFalse(wire.board.receiver.active)
        with handshake(wire) as reconnected:
            result = reconnected.motion_diagnostics()
            self.assertEqual((result['reason'],result['age_from_drive_ms'],result['lease_ms']), ('IMAGE',200,240))

    def test_250ms_image_can_drive_but_300ms_image_stops_before_lease_expiry(self):
        wire = MotionWire()
        car = handshake(wire)
        until(car.video_step)
        wire.tick += 250
        car.drive_xyz((.01, 0., 0.), (1,-1,-1), 240)
        self.assertTrue(wire.board.receiver.active)
        wire.tick += 49
        wire.board.poll()
        self.assertTrue(wire.board.receiver.active)
        wire.tick += 1
        wire.board.poll()
        self.assertFalse(wire.board.receiver.active)
        self.assertEqual(wire.board.last_stop[:4], ('IMAGE', wire.board.drive_sequence, 50, 240))
        car.stop()
        car.close()

    def test_motion_profile_checks_reported_300_and_legacy_200_limit(self):
        car = object.__new__(UsbVideoCar)
        car._token = '0123456789abcdef'
        car._sequence = 0
        def capability(command, _expected, **_options):
            _, token, sequence = command.split()
            return 'MOTION '+token+' '+sequence+' 1 300'
        with patch.object(car, '_exchange', side_effect=capability):
            car.require_motion_profile(frame_max_ms=300)
        def legacy(command, _expected, **_options):
            _, token, sequence = command.split()
            return 'MOTION '+token+' '+sequence+' 1'
        with patch.object(car, '_exchange', side_effect=legacy):
            car.require_motion_profile(frame_max_ms=200)
            with self.assertRaises(UsbVideoError):
                car.require_motion_profile(frame_max_ms=300)

    def test_unplug_and_repeat_drive_each_stop_without_an_ack_request(self):
        for fault in ('USB', 'IMAGE'):
            with self.subTest(fault=fault):
                wire = MotionWire()
                car = handshake(wire)
                until(car.video_step)
                car.drive_xyz((.01, 0., 0.), (1,-1,-1), 240)
                if fault == 'USB':
                    wire.disconnected = True
                    wire.board.poll()
                    wire.disconnected = False
                else:
                    with self.assertRaises(UsbVideoError):
                        car.drive_xyz((.01, 0., 0.), (1,-1,-1), 240)
                with handshake(wire) as reconnected:
                    result = reconnected.motion_diagnostics()
                    self.assertEqual(result['reason'], fault)
                    self.assertFalse(result['active'])

    def test_lab_uses_zero_lateral_through_the_real_motion_board_path(self):
        wire = MotionWire(clock=SimpleNamespace(ticks_ms=lambda:monotonic_ns()//1_000_000,
                                                ticks_diff=lambda a,b:a-b))
        config = replace(DEFAULT_ROAD_CONFIG, frame_max_ms=200)
        with TemporaryDirectory() as root:
            lab = Lab(root, road_follow_mode=True, road_config=config, car_rotation_deg=0, usb_motion=True)
            try:
                with (patch.object(lab.hardware, 'acquire'),
                      patch.object(lab, 'devices', return_value=[{'com':'virtual'}]),
                      patch.object(lab.reader, 'analyze', return_value=(None, vision_at(154.), {})),
                      patch('lab_service.UsbVideoCar', side_effect=lambda port:UsbVideoCar(port, transport=wire))):
                    old = lab.connect(usb_video=True, site_confirmed=True, motors_isolated=False)
                    until(lambda: lab.usb_state.get('motion_mux') and lab.get_frame())
                    lab.start_recording({'name':'motion_loopback'})
                    permission = dict(phase='road_follow', scope_seconds=3, max_action_seconds=2,
                                      max_si=[.02,0.,.13], axis_signs=[1,-1,-1], area='simulation',
                                      evidence='loopback', stopping_evidence='loopback',
                                      frame_max_ms=200, monitor_present=True, physical_stop_verified=True,
                                      clearance_verified=True, explicit_approval=True, direction_mapping_reviewed=True)
                    if config.route:
                        permission['route'] = asdict(config.route)
                    lab.grant(permission)
                    lab.begin_road_follow()
                    until(lambda: len([line for line in wire.commands if line.startswith(b'DRIVE_XY ')]) >= 2)
                    drives = [line.split() for line in wire.commands if line.startswith(b'DRIVE_XY ')]
                    self.assertTrue(all(float(words[3]) == 0 and 0 < float(words[4]) <= 2 for words in drives))
                    self.assertEqual(wire.images_requested_before_drive, 0)
                    wire.disconnected = True
                    until(lambda:lab.usb_state['phase'] == 'fault' and not lab.get_frame())
                    self.assertIsNone(lab.motion.snapshot()['scope'])
                    self.assertIsNone(lab.motion.snapshot()['pending'])
                    self.assertIsNone(lab.motion.snapshot()['owner'])
                    wire.disconnected = False
                    new = lab.connect(usb_video=True, site_confirmed=True, motors_isolated=False)
                    fresh = until(lab.get_frame)
                    self.assertNotEqual(old['stream'], new['stream'])
                    self.assertEqual(fresh['meta']['stream'], new['stream'])
                    self.assertIsNone(lab.motion.snapshot()['scope'])
                    with self.assertRaises(ValueError):
                        lab.begin_road_follow()
            finally:
                lab.close()
