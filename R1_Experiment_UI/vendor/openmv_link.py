"""Legacy OpenMV RAM-script loader. Never flashes firmware or writes the TF card.

Protocol reference: openmv/openmv v3.9.4 tools/pyopenmv.py (MIT).
Use only with the identified car port, not arbitrary serial devices.
"""
import argparse
from pathlib import Path
import struct
import time

import serial


class DebugLink:
    def __init__(self, port):
        self.serial = serial.Serial(port, 921600, timeout=1, write_timeout=1)
        self.serial.dtr = True
        self.serial.reset_input_buffer()

    def command(self, opcode, size=0, payload=None):
        header = struct.pack("<BBI", 0x30, opcode, size)
        if self.serial.write(header) != len(header):
            raise IOError("Incomplete debug command")
        if payload is not None and self.serial.write(payload) != len(payload):
            raise IOError("Incomplete script upload")
        if opcode & 0x80:
            data = self.serial.read(size)
            if len(data) != size:
                raise TimeoutError("Incomplete debug reply for opcode 0x{:02x}".format(opcode))
            return data

    def version(self):
        return struct.unpack("<III", self.command(0x80, 12))

    def running(self):
        return struct.unpack("<I", self.command(0x87, 4))[0]

    def stop(self):
        self.command(0x06)
        deadline = time.monotonic() + 3
        while self.running():
            if time.monotonic() >= deadline:
                raise TimeoutError("Previous script did not stop")
            time.sleep(0.05)

    def output(self):
        size = struct.unpack("<I", self.command(0x8E, 4))[0]
        if size > 65536:
            raise ValueError("Unexpected debug output size")
        return self.command(0x8F, size) if size else b""

    def execute(self, source):
        self.stop()
        self.output()  # Drain the previous script's diagnostics.
        payload = source.encode("utf-8")
        self.command(0x05, len(payload), payload)

    def close(self):
        self.serial.close()


PROBE = '''
import car, time
from pyb import USB_VCP
print("PROBE_BEGIN")
d = car.drive_close_loop()
try:
    d.stop()
    usb = USB_VCP()
    print("USB_RECV", hasattr(usb, "recv"))
    print("USB_SEND", hasattr(usb, "send"))
    print("USB_CONNECTED", hasattr(usb, "isconnected"))
    print("TICKS_MS", hasattr(time, "ticks_ms"))
    print("TICKS_DIFF", hasattr(time, "ticks_diff"))
    print("MOVE_CLOSE_LOOP", hasattr(d, "move_close_loop"))
    print("STOP", hasattr(d, "stop"))
    print("DRIVE_METHODS", dir(d))
    time.sleep_ms(150)
    print("WHEEL_SPEED_DEG_S", [d.get_motor_degrees_speed(i) for i in range(4)])
finally:
    d.stop()
print("PROBE_DONE")
'''


def start_receiver(port):
    """Load the current local receiver into RAM, verify STOP, release the port."""
    link = DebugLink(port)
    try:
        version = link.version()
        source = Path(__file__).with_name("usb_receiver.py").read_text(encoding="utf-8")
        source = source.rsplit('if __name__ == "__main__":', 1)[0] + "\nmain()\n"
        link.execute(source)
        time.sleep(0.25)
        if not link.running():
            raise RuntimeError("Receiver exited: " + link.output().decode("utf-8", errors="replace"))
        link.serial.baudrate = 115200
        time.sleep(0.1)
        from pc_car import Car
        with Car(port, transport=link.serial) as robot:
            robot.stop()
        return version
    finally:
        link.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--probe", action="store_true", help="Check APIs; only requests STOP")
    action.add_argument("--start-receiver", action="store_true", help="Load receiver into RAM; verify STOP")
    args = parser.parse_args()
    if args.start_receiver:
        print("FIRMWARE_VERSION", start_receiver(args.port))
        print("RECEIVER_READY; STOP acknowledged; no motion requested")
        return
    link = DebugLink(args.port)
    try:
        print("FIRMWARE_VERSION", link.version(), flush=True)
        if args.probe:
            link.execute(PROBE)
            deadline = time.monotonic() + 5
            output = bytearray()
            while time.monotonic() < deadline:
                output.extend(link.output())
                if b"PROBE_DONE" in output:
                    break
                time.sleep(0.1)
            print(output.decode("utf-8", errors="replace"))
            if b"PROBE_DONE" not in output:
                link.stop()
                raise RuntimeError("Probe did not complete; inspect diagnostics")
    finally:
        link.close()


if __name__ == "__main__":
    main()
