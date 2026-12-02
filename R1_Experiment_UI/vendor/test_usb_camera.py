"""Offline frame parsing tests. No camera or serial device is opened."""
import io
import unittest

from PIL import Image
from usb_camera import HEADER, MAX_JPEG_BYTES, UsbCamera, camera_source, parse_header


class FakeSerial:
    def __init__(self, data):
        self.data = bytearray(data)
        self.closed = False
        self.written = []

    def write(self, data):
        self.written.append(data)
        return len(data)

    def read(self, size):
        data = bytes(self.data[:min(size, 7)])
        del self.data[:len(data)]
        return data

    def close(self):
        self.closed = True


def client(data):
    camera = UsbCamera.__new__(UsbCamera)
    camera._serial = FakeSerial(data)
    camera._closed = False
    camera.resolution = "QVGA"
    return camera


class CameraTests(unittest.TestCase):
    def test_split_packet_reads_and_metadata(self):
        output = io.BytesIO()
        Image.new("RGB", (320, 240), "red").save(output, format="JPEG")
        jpeg = output.getvalue()
        camera = client(HEADER.pack(b"JPG1", 320, 240, len(jpeg), 12, 12345) + jpeg)
        frame = camera.read_frame()
        self.assertEqual((frame.width, frame.height, frame.frame_id, frame.capture_ticks_ms),
                         (320, 240, 12, 12345))
        self.assertEqual(Image.open(io.BytesIO(frame.jpeg)).size, (320, 240))
        self.assertEqual(camera._serial.written, [b"SNAP"])
        camera.close()
        self.assertEqual(camera._serial.written[-1], b"QUIT")

    def test_invalid_lengths_and_magic(self):
        for magic, size in [(b"oops", 100), (b"JPG1", 0), (b"JPG1", MAX_JPEG_BYTES + 1)]:
            with self.subTest(magic=magic, size=size):
                with self.assertRaises(ValueError):
                    parse_header(HEADER.pack(magic, 320, 240, size, 1, 0))

    def test_invalid_resolution_closes_connection(self):
        camera = client(HEADER.pack(b"JPG1", 640, 480, 4, 1, 0))
        with self.assertRaises(ValueError):
            camera.read_frame()
        self.assertTrue(camera._serial.closed)

    def test_corrupt_jpeg_closes_connection(self):
        camera = client(HEADER.pack(b"JPG1", 320, 240, 4, 1, 0) + b"nope")
        with self.assertRaises(ValueError):
            camera.read_frame()
        self.assertTrue(camera._serial.closed)

    def test_source_parameters_are_validated(self):
        text = camera_source("VGA", 65)
        self.assertIn("sensor.VGA)", text)
        self.assertIn("compress(quality=65)", text)
        self.assertNotIn(".move(", text)
        with self.assertRaises(ValueError):
            camera_source("BAD", 50)
        with self.assertRaises(ValueError):
            camera_source("QVGA", True)


if __name__ == "__main__":
    unittest.main()
