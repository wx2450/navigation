"""CAR side: launch without OpenMV IDE owning the USB serial port.

Keep the customized car firmware. This file does not move at startup.
"""

LEASE_MS = 500
MAX_SPEED_CM_S = 20
MAX_TURN_DEG_S = 90
MAX_LINE = 96


class LineDecoder:
    def __init__(self):
        self.clear()

    def clear(self):
        self.buffer = bytearray()
        self.discard = False

    def feed(self, data):
        lines = []
        for value in data:
            if value == 10:
                lines.append(None if self.discard else bytes(self.buffer))
                self.clear()
            elif not self.discard:
                if len(self.buffer) >= MAX_LINE:
                    self.buffer = bytearray()
                    self.discard = True
                    # Stop immediately, without waiting for a newline.
                    lines.append(None)
                else:
                    self.buffer.append(value)
        return lines


class Receiver:
    def __init__(self, drive, ticks_diff):
        self.drive = drive
        self.ticks_diff = ticks_diff
        self.session = None
        self.sequence = 0
        self.active = False
        self.updated = 0
        self.disconnect()

    def disconnect(self):
        self.drive.stop()
        self.active = False
        self.session = None
        self.sequence = 0

    def tick(self, now):
        if self.active and self.ticks_diff(now, self.updated) >= LEASE_MS:
            self.disconnect()

    def handle(self, line, now):
        self.tick(now)
        try:
            if line is None:
                raise ValueError("line too long")
            words = line.decode("ascii").split()
            if len(words) == 2 and words[0] == "HELLO":
                token = words[1]
                if len(token) != 16 or any(c not in "0123456789abcdef" for c in token):
                    raise ValueError("bad session")
                self.disconnect()
                self.session = token
                return ("READY " + token + " 1\n").encode("ascii")
            if len(words) not in (3, 4, 5) or self.session is None:
                raise ValueError("handshake required")
            command, token, seq = words[:3]
            sequence = int(seq)
            if token != self.session or sequence <= self.sequence:
                raise ValueError("stale command")
            if command == "STOP" and len(words) == 3:
                self.drive.stop()
                self.active = False
            elif command == "STATUS" and len(words) == 3:
                speeds = [self.drive.get_motor_speed(i) for i in range(4)]
                self.sequence = sequence
                # Telemetry deliberately does not renew the motion lease.
                return ("STATE " + token + " " + str(sequence) + " "
                        + " ".join(str(value) for value in speeds) + "\n").encode("ascii")
            elif command == "SPEED" and len(words) == 4:
                speed = float(words[3])
                # This form also rejects NaN and infinity.
                if not -MAX_SPEED_CM_S <= speed <= MAX_SPEED_CM_S:
                    raise ValueError("invalid speed")
                if speed == 0:
                    self.drive.stop()
                    self.active = False
                else:
                    self.drive.move_close_loop(0, speed, 0)
                    self.active = True
                    self.updated = now
            elif command == "DRIVE" and len(words) == 5:
                speed, turn = float(words[3]), float(words[4])
                if (not -MAX_SPEED_CM_S <= speed <= MAX_SPEED_CM_S
                        or not -MAX_TURN_DEG_S <= turn <= MAX_TURN_DEG_S):
                    raise ValueError("invalid drive vector")
                if speed == 0 and turn == 0:
                    self.drive.stop()
                    self.active = False
                else:
                    # LR is always zero: left/right keys rotate, never strafe.
                    self.drive.move_close_loop(0, speed, turn)
                    self.active = True
                    self.updated = now
            else:
                raise ValueError("unknown command")
            self.sequence = sequence
            return ("OK " + token + " " + str(sequence) + "\n").encode("ascii")
        except (ValueError, UnicodeError):
            self.disconnect()
            return b"ERR protocol\n"


class UsbControl:
    def __init__(self, drive, usb, clock):
        self.receiver = Receiver(drive, clock.ticks_diff)
        self.decoder = LineDecoder()
        self.usb = usb
        self.clock = clock

    def poll(self):
        receiver = self.receiver
        receiver.tick(self.clock.ticks_ms())
        if not self.usb.isconnected():
            if receiver.session is not None:
                self.close()
            elif self.decoder.buffer or self.decoder.discard:
                self.decoder.clear()
            return
        data = self.usb.recv(64, timeout=0)
        if data:
            for line in self.decoder.feed(data):
                reply = receiver.handle(line, self.clock.ticks_ms())
                if self.usb.send(reply, timeout=5) != len(reply):
                    self.close()
                    break

    def close(self):
        self.receiver.disconnect()
        self.decoder.clear()


def main():
    import car
    import time
    from pyb import USB_VCP, delay

    control = UsbControl(car.drive_close_loop(), USB_VCP(), time)
    try:
        while True:
            control.poll()
            delay(5)
    finally:
        control.close()


if __name__ == "__main__":
    main()
