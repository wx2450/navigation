"""Run the generated board scheduler against a deterministic lease clock."""

import unittest

from test_lab import xyz_source


class Clock:
    value = 0

    def ticks_ms(self):
        return self.value

    @staticmethod
    def ticks_diff(a, b):
        return a-b

    @staticmethod
    def ticks_add(a, b):
        return a+b


class Board:
    def __init__(self, classes, retry, capture_ms=2):
        self.clock = Clock()
        self.receiver = classes['Receiver'](self, self.clock.ticks_diff)
        self.receiver.video_retry = retry
        self.sent = []
        self.capture_ms = capture_ms
        self.closed = False
        self.update = None
        self.schedule = classes['VideoSchedule'](self, self.clock, self.snapshot, self.display, 40, 66)

    def move_close_loop(self, *values):
        pass

    def stop(self):
        pass

    def close(self):
        self.closed = True
        self.receiver.disconnect()

    def poll(self):
        if self.update is not None and self.clock.value >= self.update:
            self.receiver.updated = self.clock.value
            self.update = None
        self.receiver.tick(self.clock.value)

    def snapshot(self):
        self.clock.value += self.capture_ms
        return self.clock.value

    def display(self, frame, *, quality):
        self.clock.value += 2
        self.sent.append((self.clock.value, frame))

    def visit(self, time):
        self.clock.value = time
        self.schedule.tick()


class BoardTimingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classes = {}
        source = xyz_source(video_timing=True)
        compile(source, '<XYZ1 RAM timing>', 'exec')
        exec(compile(source.rsplit('\nrun_wifi_usb(', 1)[0], '<XYZ1 definitions>', 'exec'), cls.classes)

    def test_deferred_period_retry_without_lease_change(self):
        for retry, expected in ((False, (4, 136)), (True, (4, 76))):
            board = Board(self.classes, retry)
            board.receiver.active, board.receiver.xyz_ttl = True, 240
            board.update = 72
            for time in (0,66,69,72,132):
                board.visit(time)
            self.assertEqual(tuple(t for t,_ in board.sent), expected)
            self.assertGreater(board.receiver.video_stats[2], 0)
            self.assertEqual(board.receiver.xyz_ttl, 240)

    def test_pending_image_retry_then_drop_when_old(self):
        for update, expected_frame in ((75,72), (115,125)):
            board = Board(self.classes, True, capture_ms=10)
            board.receiver.active, board.receiver.xyz_ttl = True, 240
            board.schedule.next_frame = 62
            board.update = update
            board.visit(62)
            self.assertFalse(board.sent)
            self.assertEqual(board.receiver.video_stats[3],1)
            board.visit(update)
            self.assertEqual(board.sent[0][1], expected_frame)
            self.assertEqual(board.receiver.video_stats[6], int(update == 115))

    def test_unchanged_overrun_shutdown_and_stationary_stats(self):
        board = Board(self.classes, True, capture_ms=176)
        token = b'0123456789abcdef'
        board.receiver.handle(b'HELLO '+token, 0)
        reply = board.receiver.handle(b'VIDSTAT '+token+b' 1', 0)
        self.assertTrue(reply.startswith(b'TIMING '+token+b' 1 '))
        self.assertFalse(board.receiver.active)
        board.receiver.handle(b'DRIVE_XY '+token+b' 2 0 1 0 240', 0)
        with self.assertRaisesRegex(RuntimeError, 'timing budget'):
            board.visit(0)
        self.assertTrue(board.closed)
        self.assertFalse(board.receiver.active)

    def test_low_payload_profile_only_changes_capture_settings(self):
        initial = xyz_source(video_timing=True)
        fast = xyz_source(video_timing=True, video_fast=True)
        compile(fast, '<XYZ1 RAM 20 FPS>', 'exec')
        self.assertEqual(fast, initial.replace("run_wifi_usb('QVGA', 40, 15, None)",
                                              "run_wifi_usb('QVGA', 28, 20, None)"))
        self.assertIn("run_wifi_usb('QVGA', 28, 20, None)", fast)
