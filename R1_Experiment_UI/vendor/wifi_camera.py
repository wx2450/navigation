"""Read JPEG frames from the local ESP32 HTTP MJPEG stream."""
from dataclasses import dataclass
import time
from urllib.request import ProxyHandler, build_opener, Request


MAX_FRAME_SIZE = 512 * 1024
MAX_LINE_SIZE = 4096


@dataclass(frozen=True)
class WifiFrame:
    jpeg: bytes
    frame_id: int
    received_monotonic: float
    overread_payload: bytes | None = None


class WifiCamera:
    def __init__(self, url, timeout=3):
        opener = build_opener(ProxyHandler({}))
        request = Request(url, headers={"Accept": "multipart/x-mixed-replace"})
        self.response = opener.open(request, timeout=timeout)
        content_type = self.response.headers.get_content_type()
        boundary = self.response.headers.get_param("boundary")
        if content_type != "multipart/x-mixed-replace" or not boundary:
            self.response.close()
            raise ValueError("URL did not return MJPEG. Use the stream URL printed by the car.")
        try:
            self.boundary = b"--" + boundary.encode("ascii")
        except UnicodeError:
            self.response.close()
            raise ValueError("Invalid MJPEG boundary") from None
        self.frame_id = 0
        self._boundary_consumed = False

    def _line(self):
        line = self.response.readline(MAX_LINE_SIZE + 1)
        if not line:
            raise EOFError("Wi-Fi video stream ended")
        if len(line) > MAX_LINE_SIZE:
            raise ValueError("MJPEG header exceeds the line limit")
        return line.rstrip(b"\r\n")

    def read_frame(self):
        if self._boundary_consumed:
            self._boundary_consumed = False
        else:
            boundary = self._line()
            if not boundary:  # Standard CRLF between JPEG data and the next delimiter.
                boundary = self._line()
            if boundary != self.boundary:
                raise ValueError("Unexpected MJPEG frame delimiter")
        length = None
        for _ in range(16):
            line = self._line()
            if not line:
                break
            field, _, value = line.partition(b":")
            if field.lower() == b"content-length":
                length = int(value.strip())
        else:
            raise ValueError("Too many MJPEG part headers")
        if length is None or not 4 <= length <= MAX_FRAME_SIZE:
            raise ValueError("Missing or invalid JPEG length")
        jpeg = self.response.read(length)
        received = time.monotonic()
        if len(jpeg) != length or not jpeg.startswith(b"\xff\xd8"):
            raise ValueError("Incomplete or invalid Wi-Fi JPEG")
        overread = None
        if not jpeg.endswith(b"\xff\xd9"):
            end = jpeg.rfind(b"\xff\xd9")
            delimiter = b"\r\n" + self.boundary + b"\r\n"
            suffix = jpeg[end+2:]
            if end < 2 or len(suffix) < 4 or not delimiter.startswith(suffix):
                raise ValueError("Incomplete or invalid Wi-Fi JPEG")
            # Some ESP32 parts declare a length that consumes the start of the next delimiter.
            remaining = delimiter[len(suffix):]
            if remaining and self.response.read(len(remaining)) != remaining:
                raise ValueError("JPEG length overread does not match the next MJPEG boundary")
            self._boundary_consumed = True
            overread, jpeg = jpeg, jpeg[:end+2]
        self.frame_id += 1
        return WifiFrame(jpeg, self.frame_id, received, overread)

    def close(self):
        self.response.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
