"""PC-side USB controller. Requires Python 3 and pyserial.

Single-threaded API. No background heartbeat: a stalled application must stop.
"""
import math
import time
import uuid


class CarConnectionError(RuntimeError):
    pass


class DriveInterrupted(Exception):
    """The serial owner must service a pending STOP before any further exchange."""


class Car:
    def __init__(self, port, *, transport=None):
        self._token = uuid.uuid4().hex[:16]
        self._sequence = 0
        self._buffer = bytearray()
        self._closed = False
        if transport is None:
            try:
                import serial
            except ImportError as exc:
                raise RuntimeError("Install dependency: python -m pip install pyserial") from exc
            transport = serial.Serial(
                port, baudrate=115200, timeout=0.02, write_timeout=0.2,
                xonxoff=False, rtscts=False, dsrdtr=False,
            )
        self._serial = transport
        try:
            self._serial.dtr = True
            self._serial.reset_input_buffer()
            self._exchange("HELLO " + self._token,
                           "READY " + self._token + " 1", timeout=1.5)
        except BaseException:
            self._emergency_close()
            raise

    def _emergency_close(self):
        if self._closed:
            return
        try:
            self._serial.reset_output_buffer()
            self._sequence += 1
            # Newline breaks a partial frame; invalid frames also stop the car.
            message = "\nSTOP {} {}\n".format(self._token, self._sequence)
            self._serial.write(message.encode("ascii"))
        except Exception:
            pass  # The independent on-car command lease handles lost transport.
        finally:
            try:
                self._serial.close()
            finally:
                self._closed = True

    def _exchange(self, command, expected, timeout=0.25, prefix=False, *, interrupt=None, written=None):
        if self._closed:
            raise CarConnectionError("Connection is closed; reconnect before moving")
        try:
            payload = (command + "\n").encode("ascii")
            if interrupt and interrupt():
                raise DriveInterrupted()
            if self._serial.write(payload) != len(payload):
                raise CarConnectionError("Incomplete USB write")
            if written:
                written()
            deadline = time.monotonic() + timeout
            hello = command.startswith("HELLO ")
            resend_hello = hello
            while time.monotonic() < deadline:
                if interrupt and interrupt():
                    raise DriveInterrupted()
                data = self._serial.read(1)
                if not data:
                    continue
                if data == b"\n":
                    line = self._buffer.decode("ascii").strip()
                    self._buffer.clear()
                    if line == expected or (prefix and line.startswith(expected + " ")):
                        return line
                    if resend_hello and line == "ERR protocol":
                        # A previous USB session can leave a partial line at the receiver.
                        # HELLO always stops the board; accept only this token's READY.
                        resend_hello = False
                        if self._serial.write(payload) != len(payload):
                            raise CarConnectionError("Incomplete USB handshake write")
                        continue
                    if line.startswith("ERR"):
                        raise CarConnectionError("Car rejected command: " + line)
                else:
                    self._buffer.extend(data)
                    if len(self._buffer) > 96:
                        raise CarConnectionError("Invalid USB response")
            raise CarConnectionError(
                "No matching reply. Start usb_receiver.py on the car and release the IDE port."
            )
        except DriveInterrupted:
            raise
        except BaseException:
            self._emergency_close()
            raise

    @staticmethod
    def _number(value, name, low, high):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not low <= value <= high):
            raise ValueError("{} must be in [{}, {}]".format(name, low, high))

    def move(self, direction, speed_cm_s):
        """Set speed; repeat at ~10 Hz. Car stops after 500 ms without updates.

        This returns after acceptance, not after traveling a distance.
        After a command lease expires a new Car connection is required.
        """
        try:
            if direction not in ("forward", "backward", "stop"):
                raise ValueError("Use forward, backward, or stop")
            if direction == "stop":
                self.stop()
                return
            self._number(speed_cm_s, "speed_cm_s", 0, 20)
            speed = speed_cm_s if direction == "forward" else -speed_cm_s
            self._sequence += 1
            self._exchange("SPEED {} {} {:.4f}".format(self._token, self._sequence, speed),
                           "OK {} {}".format(self._token, self._sequence))
        except BaseException:
            self._emergency_close()
            raise

    def stop(self):
        self._sequence += 1
        self._exchange("STOP {} {}".format(self._token, self._sequence),
                       "OK {} {}".format(self._token, self._sequence))

    def drive(self, speed_cm_s=0, turn_deg_s=0):
        """Set signed forward speed and turn rate; no lateral movement.

        Refresh at ~10 Hz while moving. Positive turn is the default right-turn
        convention; check physical direction on the car before ground use.
        Requires the receiver version that supports the DRIVE command.
        """
        try:
            self._number(speed_cm_s, "speed_cm_s", -20, 20)
            self._number(turn_deg_s, "turn_deg_s", -90, 90)
            self._sequence += 1
            self._exchange("DRIVE {} {} {:.4f} {:.4f}".format(
                self._token, self._sequence, speed_cm_s, turn_deg_s),
                "OK {} {}".format(self._token, self._sequence))
        except BaseException:
            self._emergency_close()
            raise

    def wheel_speeds(self):
        """Read four signed encoder wheel speeds in cm/s; does not renew motion."""
        self._sequence += 1
        try:
            reply = self._exchange(
                "STATUS {} {}".format(self._token, self._sequence),
                "STATE {} {}".format(self._token, self._sequence), prefix=True,
            )
            fields = reply.split()
            if len(fields) != 7:
                raise CarConnectionError("Invalid telemetry field count")
            speeds = tuple(float(value) for value in fields[3:])
            if not all(math.isfinite(value) for value in speeds):
                raise CarConnectionError("Invalid telemetry values")
            return speeds
        except BaseException:
            self._emergency_close()
            raise

    def run_for(self, direction, speed_cm_s, seconds):
        """Keep refreshing the speed during a bounded PC-side action, then stop."""
        try:
            self._number(seconds, "seconds", 0.01, 60)
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                self.move(direction, speed_cm_s)
                time.sleep(max(0, min(0.1, deadline - time.monotonic())))
        finally:
            if not self._closed:
                self.stop()

    def forward(self, speed_cm_s, seconds):
        self.run_for("forward", speed_cm_s, seconds)

    def backward(self, speed_cm_s, seconds):
        self.run_for("backward", speed_cm_s, seconds)

    def close(self):
        if not self._closed:
            try:
                self.stop()
            finally:
                if not self._closed:
                    self._serial.close()
                    self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            self.close()
        else:
            try:
                self.close()
            except Exception:
                pass  # Preserve the application's original exception.


def main():
    import argparse
    parser = argparse.ArgumentParser(description="USB car control (speed in cm/s)")
    parser.add_argument("--list", action="store_true", help="List PC serial ports; never moves")
    parser.add_argument("--port", help="Car serial port, e.g. COM5")
    parser.add_argument("--action", choices=("stop", "forward", "backward"), default="stop")
    parser.add_argument("--speed", type=float, default=8)
    parser.add_argument("--seconds", type=float, default=0.5)
    args = parser.parse_args()
    if args.list:
        from serial.tools import list_ports
        for port in list_ports.comports():
            print("{}: {} ({})".format(port.device, port.description, port.hwid))
        return
    if not args.port:
        parser.error("Provide --port COMx or use --list")
    with Car(args.port) as robot:
        if args.action == "stop":
            robot.stop()
            print("Car acknowledged STOP; USB communication verified")
        else:
            robot.run_for(args.action, args.speed, args.seconds)
            print("Action completed; car acknowledged STOP")


if __name__ == "__main__":
    main()
