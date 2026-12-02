"""300ms fragment waiting stays interruptible and never publishes incomplete JPEGs."""
import unittest
from unittest.mock import patch

from test_usb_video_lab import Wire, board_definitions
from usb_video import UsbVideoCar, UsbVideoError


class UsbSliceTimeoutTest(unittest.TestCase):
    def rig(self):
        wire = Wire(board_definitions())
        car = UsbVideoCar('virtual', transport=wire)
        car.stop()
        car.enable_xyz()
        car.enable_video()
        return wire, car

    def test_first_and_missing_middle_fragments_wait_until_exact_300ms_boundary(self):
        for middle in (False, True):
            with self.subTest(middle=middle):
                wire, car = self.rig()
                clock = [1_000_000_000]
                try:
                    with patch('usb_video.monotonic_ns', side_effect=lambda:clock[0]):
                        if middle:
                            self.assertIsNone(car.video_step())
                            self.assertEqual(car.in_flight_image()['jpeg_bytes_received'], 512)
                        wire.fault = 'missing' if middle else 'hold'
                        self.assertIsNone(car.video_step())
                        waiting = car.in_flight_image()
                        self.assertEqual(waiting['stage'], 'jpeg_in_progress' if middle else 'waiting_first_fragment')
                        started = waiting['pending_request_ns']
                        clock[0] = started+299_999_999
                        self.assertIsNone(car.video_step())
                        self.assertEqual(car.stats['frames'], 0)
                        clock[0] = started+300_000_000
                        with self.assertRaisesRegex(UsbVideoError, 'USB 图像分片超时'):
                            car.video_step()
                        self.assertEqual(car.stats['frames'], 0)
                finally:
                    car.close()

    def test_interrupt_and_stop_preempt_the_longer_fragment_wait(self):
        wire, car = self.rig()
        clock = [1_000_000_000]
        try:
            with patch('usb_video.monotonic_ns', side_effect=lambda:clock[0]):
                self.assertIsNone(car.video_step())
                self.assertEqual(car.in_flight_image()['jpeg_bytes_received'], 512)
                wire.fault = 'hold'
                self.assertIsNone(car.video_step())
                started = car.in_flight_image()['pending_request_ns']
                clock[0] = started+200_000_000
                sent = len(wire.commands)
                car.interrupt_requested = lambda:True
                self.assertIsNone(car.video_step())
                self.assertEqual(len(wire.commands), sent)
                car.stop()  # STOP ignores the image interrupt and receives its own acknowledgement.
                self.assertTrue(wire.commands[-1].startswith(b'STOP '))
                self.assertEqual(car.in_flight_image()['stage'], 'idle')
                self.assertEqual(car.stats['frames'], 0)
                self.assertEqual(car.stats['discarded_fragments'], 1)
        finally:
            car.close()


if __name__ == '__main__':
    unittest.main()
