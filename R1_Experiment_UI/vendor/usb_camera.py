"""PC API for request-driven USB JPEG capture from the customized OpenMV car."""
from dataclasses import dataclass
from pathlib import Path
import struct
import time


HEADER = struct.Struct("<4sHHIII")
MAX_JPEG_BYTES = 512 * 1024
SIZES = {"QQVGA": (160, 120), "QVGA": (320, 240), "VGA": (640, 480)}


@dataclass(frozen=True)
class CameraFrame:
    jpeg: bytes
    width: int
    height: int
    frame_id: int
    capture_ticks_ms: int  # On-car time before snapshot(), not synchronized to PC.
    received_monotonic: float
    request_ms: float      # PC request-to-reply duration, NOT exposure-to-display latency.


def parse_header(data):
    if len(data) != HEADER.size:
        raise ValueError("Incomplete image header")
    magic, width, height, length, sequence, ticks = HEADER.unpack(data)
    if magic != b"JPG1":
        raise ValueError("Unexpected camera reply; reconnect and reload the capture program")
    if (width, height) not in SIZES.values():
        raise ValueError("Unexpected camera dimensions")
    if not 4 <= length <= MAX_JPEG_BYTES:
        raise ValueError("Invalid JPEG length")
    return width, height, length, sequence, ticks


def camera_source(resolution="QVGA", quality=50):
    if resolution not in SIZES:
        raise ValueError("Use QQVGA, QVGA, or VGA")
    if isinstance(quality, bool) or not isinstance(quality, int) or not 10 <= quality <= 80:
        raise ValueError("JPEG quality must be an integer in 10..80")
    source = Path(__file__).with_name("camera_receiver.py").read_text(encoding="utf-8")
    source = source.replace("sensor.QVGA)  # CAMERA_FRAME_SIZE",
                            "sensor.{})  # CAMERA_FRAME_SIZE".format(resolution))
    source = source.replace("quality=50)  # CAMERA_JPEG_QUALITY",
                            "quality={})  # CAMERA_JPEG_QUALITY".format(quality))
    return source.rsplit('if __name__ == "__main__":', 1)[0] + "\nmain()\n"


class UsbCamera:
    def __init__(self, port, resolution="QVGA", quality=50):
        source = camera_source(resolution, quality)
        from openmv_link import DebugLink
        link = DebugLink(port)
        self._serial = link.serial
        self._closed = False
        self.resolution = resolution
        self.sensor_id = None
        try:
            self.firmware_version = link.version()
            link.execute(source)
            deadline = time.monotonic() + 7
            diagnostics = bytearray()
            while time.monotonic() < deadline:
                diagnostics.extend(link.output())
                if b"CAMERA_INITIALIZED " in diagnostics:
                    text = diagnostics.decode("utf-8", errors="replace")
                    for line in text.splitlines():
                        if line.startswith("CAMERA_INITIALIZED ") and len(line.split()) >= 4:
                            self.sensor_id = int(line.split()[1])
                    if self.sensor_id is not None:
                        break
                if not link.running():
                    raise RuntimeError("Camera initialization failed: "
                                       + diagnostics.decode("utf-8", errors="replace"))
                time.sleep(0.1)
            else:
                raise TimeoutError("Camera initialization timed out: "
                                   + diagnostics.decode("utf-8", errors="replace"))
            self._serial.baudrate = 115200
            self._serial.timeout = 0.1
            self._serial.write_timeout = 1
            time.sleep(0.1)
            self._serial.reset_input_buffer()
        except BaseException:
            try:
                link.stop()
            finally:
                link.close()
                self._closed = True
            raise

    def _read_exact(self, size, deadline):
        result = bytearray()
        while len(result) < size:
            if time.monotonic() >= deadline:
                raise TimeoutError("USB camera frame timed out")
            data = self._serial.read(size - len(result))
            if data:
                result.extend(data)
        return bytes(result)

    def read_frame(self):
        if self._closed:
            raise RuntimeError("Camera connection is closed")
        try:
            started = time.monotonic()
            if self._serial.write(b"SNAP") != 4:
                raise IOError("Incomplete capture request")
            deadline = started + 2.5
            width, height, size, sequence, ticks = parse_header(self._read_exact(HEADER.size, deadline))
            if (width, height) != SIZES[self.resolution]:
                raise ValueError("Capture dimensions do not match the selected resolution")
            jpeg = self._read_exact(size, deadline)
            if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
                raise ValueError("Invalid JPEG frame")
            received = time.monotonic()
            return CameraFrame(jpeg, width, height, sequence, ticks,
                               received, (received - started) * 1000)
        except BaseException:
            self.close()
            raise

    def close(self):
        if not self._closed:
            try:
                self._serial.write(b"QUIT")
            except Exception:
                pass
            finally:
                self._serial.close()
                self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()
