"""Generated RAM loopback: retire a motion token, renew only stopped observation."""
import unittest
from unittest.mock import patch

from test_usb_motion import MotionWire, handshake
from test_lab import until
from usb_video import UsbVideoCar, UsbVideoError


class StoppedSessionTransportTest(unittest.TestCase):
    @staticmethod
    def commands(wire, prefix):
        return [line for line in wire.commands if line.startswith(prefix)]

    def test_retired_stop_then_old_status_timeout_renews_same_transport_without_drive(self):
        wire = MotionWire()
        old = handshake(wire)
        replacement = None
        try:
            until(old.video_step)
            old.drive_xyz((.012, 0., 0.), (1,-1,-1), 52)
            drives = len(self.commands(wire, b'DRIVE_XY '))
            wire.tick += 60
            old.stop()  # The guard retires the lease before handling this STOP.
            self.assertFalse(wire.board.receiver.active)
            self.assertIsNone(wire.board.receiver.session)
            self.assertEqual(wire.board.last_stop[0], 'LEASE')
            with self.assertRaisesRegex(UsbVideoError, 'USB 控制回执超时'):
                old.wheel_speeds()  # Exact prior defect: 0.25s waiting for old STATUS.
            old_token = old._token
            with patch('serial.Serial', side_effect=AssertionError('must reuse open transport')):
                replacement = old.renew_stopped_session('virtual')
            self.assertIs(replacement._serial, wire)
            self.assertNotEqual(replacement._token, old_token)
            self.assertTrue(old._closed)
            old.close()
            self.assertFalse(wire.closed)
            replacement.stop()
            replacement.enable_xyz()
            replacement.enable_video()
            self.assertEqual(replacement.require_motion_profile(300), 300)
            self.assertEqual(replacement.wheel_speeds(), (0., 0., 0., 0.))
            image = until(replacement.video_step)
            self.assertGreater(len(image.jpeg), 0)
            self.assertFalse(wire.board.receiver.active)
            self.assertEqual(len(self.commands(wire, b'DRIVE_XY ')), drives)
            self.assertEqual(len(self.commands(wire, b'HELLO ')), 2)
        finally:
            (replacement or old).close()

    def test_missing_stop_confirmation_cannot_send_new_hello(self):
        for after_drive in (False, True):
            with self.subTest(after_drive=after_drive):
                wire = MotionWire()
                car = handshake(wire) if after_drive else UsbVideoCar('virtual', transport=wire)
                try:
                    if after_drive:
                        until(car.video_step)
                        car.drive_xyz((.01, 0., 0.), (1,-1,-1), 240)
                    before = len(self.commands(wire, b'HELLO '))
                    with self.assertRaisesRegex(UsbVideoError, '已确认STOP'):
                        car.renew_stopped_session('virtual')
                    self.assertEqual(len(self.commands(wire, b'HELLO ')), before)
                    self.assertFalse(wire.closed)
                finally:
                    car.close()

    def test_packet_error_retained_during_stop_cannot_be_hidden_by_renewal(self):
        wire = MotionWire()
        car = handshake(wire)
        try:
            wire.outgoing.extend(b'\x00invalid\x00')  # Bad COBS before the matching STOP.
            car.stop()
            self.assertIsInstance(car._saved_error, UsbVideoError)
            self.assertFalse(wire.board.receiver.active)
            before = len(self.commands(wire, b'HELLO '))
            with self.assertRaisesRegex(UsbVideoError, '封包错误'):
                car.renew_stopped_session('virtual')
            self.assertEqual(len(self.commands(wire, b'HELLO ')), before)
        finally:
            car.close()


if __name__ == '__main__':
    unittest.main()
