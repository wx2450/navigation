"""Offline protocol tests. No serial ports are opened and no motors are used."""
import unittest
from unittest.mock import patch

import pc_car
from usb_receiver import LineDecoder, Receiver


TOKEN = "0123456789abcdef"


class Clock:
    def __init__(self):
        self.seconds = 0
        self.receivers = []

    def monotonic(self):
        return self.seconds

    def sleep(self, seconds):
        self.seconds += seconds
        for receiver in self.receivers:
            receiver.tick(self.millis())

    def millis(self):
        return int(round(self.seconds * 1000))


class Drive:
    def __init__(self):
        self.speed = 0
        self.history = []

    def stop(self):
        self.speed = 0
        self.history.append(("stop",))

    def move_close_loop(self, lr, fb, turn):
        self.speed = fb
        self.history.append((lr, fb, turn))

    def get_motor_speed(self, index):
        return self.speed


class Loopback:
    """In-memory transport connecting the real PC client to the real receiver."""
    def __init__(self, clock):
        self.clock = clock
        self.drive = Drive()
        self.receiver = Receiver(self.drive, lambda a, b: a - b)
        self.decoder = LineDecoder()
        self.clock.receivers.append(self.receiver)
        self.incoming = bytearray()
        self.closed = False
        self.drop_replies = False

    def reset_input_buffer(self):
        self.incoming.clear()

    def reset_output_buffer(self):
        pass

    def write(self, data):
        if self.closed:
            raise OSError("port closed")
        for line in self.decoder.feed(data):
            reply = self.receiver.handle(line, self.clock.millis())
            if not self.drop_replies:
                self.incoming.extend(reply)
        return len(data)

    def read(self, count):
        self.clock.sleep(0.001)
        data = bytes(self.incoming[:count])
        del self.incoming[:count]
        return data

    def close(self):
        self.closed = True


class ReceiverTests(unittest.TestCase):
    def setUp(self):
        self.drive = Drive()
        self.receiver = Receiver(self.drive, lambda a, b: a - b)
        self.receiver.handle(("HELLO " + TOKEN).encode(), 0)

    def send(self, command, now=0):
        return self.receiver.handle(command.encode(), now)

    def test_startup_and_handshake_do_not_move(self):
        self.assertTrue(all(event == ("stop",) for event in self.drive.history))

    def test_speed_is_signed_cm_per_second(self):
        self.send("SPEED " + TOKEN + " 1 8.5")
        self.assertEqual(self.drive.history[-1], (0, 8.5, 0))
        self.send("SPEED " + TOKEN + " 2 -5")
        self.assertEqual(self.drive.speed, -5)

    def test_drive_rotates_without_strafing_and_combines_forward(self):
        self.send("DRIVE " + TOKEN + " 1 0 -30")
        self.assertEqual(self.drive.history[-1], (0, 0, -30))
        self.send("DRIVE " + TOKEN + " 2 8 30")
        self.assertEqual(self.drive.history[-1], (0, 8, 30))
        self.send("DRIVE " + TOKEN + " 3 0 0")
        self.assertEqual(self.drive.history[-1], ("stop",))

    def test_turn_only_also_expires(self):
        self.send("DRIVE " + TOKEN + " 1 0 30", 100)
        self.receiver.tick(600)
        self.assertEqual(self.drive.history[-1], ("stop",))
        self.assertIsNone(self.receiver.session)

    def test_invalid_drive_vectors_stop(self):
        for vector in ("21 0", "0 91", "0 -91", "nan 30", "8 nan", "8 inf"):
            self.send("HELLO " + TOKEN)
            self.send("DRIVE " + TOKEN + " 1 8 0")
            self.assertTrue(self.send("DRIVE " + TOKEN + " 2 " + vector).startswith(b"ERR"))
            self.assertEqual(self.drive.history[-1], ("stop",))

    def test_lease_expiry_stops_and_requires_new_handshake(self):
        self.send("SPEED " + TOKEN + " 1 8", 100)
        self.receiver.tick(599)
        self.assertEqual(self.drive.speed, 8)
        self.receiver.tick(600)
        self.assertEqual(self.drive.speed, 0)
        self.assertTrue(self.send("SPEED " + TOKEN + " 2 8", 601).startswith(b"ERR"))

    def test_tick_wrap_uses_provided_difference(self):
        period = 1024
        diff = lambda a, b: (a - b + period // 2) % period - period // 2
        receiver = Receiver(self.drive, diff)
        receiver.handle(("HELLO " + TOKEN).encode(), 900)
        receiver.handle(("SPEED " + TOKEN + " 1 8").encode(), 900)
        receiver.tick(375)  # 499 ms later, after counter wrap.
        self.assertEqual(self.drive.speed, 8)
        receiver.tick(376)
        self.assertEqual(self.drive.speed, 0)

    def test_invalid_values_stop(self):
        for value in ("nan", "inf", "-inf", "20.1", "-20.1", "oops"):
            with self.subTest(value=value):
                self.send("HELLO " + TOKEN)
                self.send("SPEED " + TOKEN + " 1 8")
                reply = self.send("SPEED " + TOKEN + " 2 " + value)
                self.assertTrue(reply.startswith(b"ERR"))
                self.assertEqual(self.drive.speed, 0)

    def test_replayed_sequence_and_wrong_session_stop(self):
        for command in ("SPEED " + TOKEN + " 1 9", "STOP ffffffffffffffff 2"):
            self.send("HELLO " + TOKEN)
            self.send("SPEED " + TOKEN + " 1 8")
            self.assertTrue(self.send(command).startswith(b"ERR"))
            self.assertEqual(self.drive.speed, 0)

    def test_stop_and_disconnect(self):
        self.send("SPEED " + TOKEN + " 1 8")
        self.send("STOP " + TOKEN + " 2")
        self.assertEqual(self.drive.speed, 0)
        self.send("SPEED " + TOKEN + " 3 -5")
        self.receiver.disconnect()
        self.assertEqual(self.drive.speed, 0)
        self.assertIsNone(self.receiver.session)

    def test_telemetry_does_not_extend_motion(self):
        self.send("SPEED " + TOKEN + " 1 8", 0)
        reply = self.send("STATUS " + TOKEN + " 2", 400)
        self.assertEqual(reply, ("STATE " + TOKEN + " 2 8.0 8.0 8.0 8.0\n").encode())
        self.receiver.tick(500)
        self.assertEqual(self.drive.speed, 0)

    def test_split_combined_and_oversized_frames(self):
        decoder = LineDecoder()
        self.assertEqual(decoder.feed(b"HEL"), [])
        self.assertEqual(decoder.feed(b"LO abc\nSTOP abc 1\n"),
                         [b"HELLO abc", b"STOP abc 1"])
        self.send("SPEED " + TOKEN + " 1 8")
        for line in decoder.feed(b"x" * 200):
            self.receiver.handle(line, 0)
        self.assertEqual(self.drive.speed, 0)
        self.assertLessEqual(len(decoder.buffer), 96)
        self.assertEqual(decoder.feed(b"\nHELLO abc\n"), [None, b"HELLO abc"])


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.transport = Loopback(self.clock)
        self.patcher = patch.object(pc_car, "time", self.clock)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.robot = pc_car.Car("FAKE", transport=self.transport)
        self.addCleanup(self.robot.close)

    def test_connection_never_moves(self):
        self.assertEqual(self.transport.drive.speed, 0)
        self.assertTrue(all(e == ("stop",) for e in self.transport.drive.history))

    def test_wheel_telemetry(self):
        self.robot.move("forward", 8)
        self.assertEqual(self.robot.wheel_speeds(), (8, 8, 8, 8))
        self.robot.stop()
        self.assertEqual(self.robot.wheel_speeds(), (0, 0, 0, 0))

    def test_drive_client_and_previous_api_work_together(self):
        self.robot.drive(0, -30)
        self.assertEqual(self.transport.drive.history[-1], (0, 0, -30))
        self.robot.move("forward", 5)
        self.assertEqual(self.transport.drive.history[-1], (0, 5, 0))
        self.robot.drive(8, 30)
        self.assertEqual(self.transport.drive.history[-1], (0, 8, 30))
        self.robot.stop()
        self.assertEqual(self.transport.drive.history[-1], ("stop",))

    def test_invalid_turn_closes_connection_and_stops(self):
        self.robot.drive(0, 30)
        with self.assertRaises(ValueError):
            self.robot.drive(0, 91)
        self.assertTrue(self.transport.closed)
        self.assertEqual(self.transport.drive.history[-1], ("stop",))

    def test_timed_motion_refreshes_and_stops(self):
        self.robot.forward(8, seconds=1)
        speeds = [e[1] for e in self.transport.drive.history if len(e) == 3]
        self.assertGreater(len(speeds), 5)
        self.assertTrue(all(speed == 8 for speed in speeds))
        self.assertEqual(self.transport.drive.speed, 0)
        self.robot.backward(5, seconds=0.2)
        self.assertIn((0, -5, 0), self.transport.drive.history)
        self.assertEqual(self.transport.drive.speed, 0)

    def test_application_stall_stops_without_background_thread(self):
        self.robot.move("forward", 8)
        self.clock.sleep(0.501)
        self.assertEqual(self.transport.drive.speed, 0)
        with self.assertRaises(pc_car.CarConnectionError):
            self.robot.move("forward", 8)
        self.assertTrue(self.transport.closed)

    def test_missing_ack_closes_and_stops(self):
        self.transport.drop_replies = True
        with self.assertRaises(pc_car.CarConnectionError):
            self.robot.move("forward", 8)
        self.assertTrue(self.transport.closed)
        self.assertEqual(self.transport.drive.speed, 0)

    def test_invalid_pc_command_stops_previous_motion(self):
        self.robot.move("forward", 8)
        with self.assertRaises(ValueError):
            self.robot.move("forward", float("nan"))
        self.assertEqual(self.transport.drive.speed, 0)
        self.assertTrue(self.transport.closed)

    def test_context_exception_stops(self):
        with self.assertRaisesRegex(RuntimeError, "application failure"):
            with self.robot:
                self.robot.move("backward", 5)
                raise RuntimeError("application failure")
        self.assertTrue(self.transport.closed)
        self.assertEqual(self.transport.drive.speed, 0)


if __name__ == "__main__":
    unittest.main()
