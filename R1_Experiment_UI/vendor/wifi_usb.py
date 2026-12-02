"""Load ESP32 video and USB motor control together on the car."""
import argparse
import io
import json
from pathlib import Path
import queue
import sys
import threading
import time
from urllib.parse import urlsplit

from openmv_link import DebugLink
from pc_car import Car
from wifi_camera import WifiCamera


READY = b"WIFI_USB_READY "
DEFAULT_VIDEO_FPS = 15
MAX_VIDEO_FPS = 25


def build_source(resolution, quality, fps, station=None):
    if resolution not in ("QQVGA", "QVGA"):
        raise ValueError("Use QQVGA or QVGA for simultaneous video and motor control")
    if type(quality) is not int or not 10 <= quality <= 60:
        raise ValueError("JPEG quality must be an integer from 10 to 60")
    if type(fps) is not int or not 1 <= fps <= MAX_VIDEO_FPS:
        raise ValueError("FPS must be an integer from 1 to {}".format(MAX_VIDEO_FPS))
    if station is not None:
        ssid, password = station
        # These strings go directly to the car over USB.
        if not 1 <= len(ssid.encode("utf-8")) <= 32 or not ssid.isprintable():
            raise ValueError("Wi-Fi 名称需为 1–32 字节的可打印文本")
        if not 8 <= len(password) <= 63 or not all(" " <= ch <= "~" for ch in password):
            raise ValueError("Wi-Fi 密码需为 8–63 位的可打印 ASCII 字符")
    folder = Path(__file__).parent
    usb = (folder / "usb_receiver.py").read_text(encoding="utf-8")
    usb = usb.split("\ndef main():", 1)[0]
    video = (folder / "wifi_usb_receiver.py").read_text(encoding="utf-8")
    return usb + "\n\n" + video + "\nrun_wifi_usb(%r, %d, %d, %r)\n" % (resolution, quality, fps, station)


def wait_ready(link, configuring=False):
    pending = bytearray()
    deadline = time.monotonic() + (75 if configuring else 35)
    diagnostics = []
    while time.monotonic() < deadline:
        pending.extend(link.output())
        while b"\n" in pending:
            line, _, pending = pending.partition(b"\n")
            line = line.strip()
            if line.startswith(READY):
                return json.loads(line[len(READY):])
            if not configuring:
                diagnostics.append(line.decode("utf-8", errors="replace"))
        if not link.running():
            if configuring:
                raise RuntimeError("小车未完成 Wi-Fi 配置。请核对网络名称、密码与 2.4 GHz 支持。")
            diagnostics.append(link.output().decode("utf-8", errors="replace"))
            raise RuntimeError("Combined receiver exited: " + "\n".join(diagnostics)[-1600:])
        time.sleep(0.12)
    raise TimeoutError("ESP32 video and USB startup timed out")


def start_wifi_usb(port, resolution="QVGA", quality=40, fps=DEFAULT_VIDEO_FPS, *, station=None):
    """Load the combined car service in RAM. Return Wi-Fi and image settings."""
    source = build_source(resolution, quality, fps, station)
    link = DebugLink(port)
    try:
        version = link.version()
        link.execute(source)
        # A just-uploaded script may need a scheduling cycle to start.
        time.sleep(0.25)
        settings = wait_ready(link, configuring=station is not None)
        if not settings["url"].startswith("http://"):
            settings["url"] = "http://" + settings["url"]
        parsed = urlsplit(settings["url"])
        if not parsed.hostname or parsed.scheme != "http":
            raise ValueError("Invalid stream URL received from ESP32")
        link.serial.baudrate = 115200
        link.serial.timeout = 0.02
        link.serial.write_timeout = 0.2
        time.sleep(0.1)
        with Car(port, transport=link.serial) as robot:
            robot.stop()
        return {**settings, "port": port, "firmware": version, "fps_limit": fps, "quality": quality}
    finally:
        link.close()


def check_concurrent(port, url, count=20):
    """Receive Wi-Fi images while sending zero-velocity USB commands."""
    from PIL import Image

    result = queue.Queue(maxsize=1)

    def receive():
        try:
            with WifiCamera(url) as camera:
                first = last = max_gap = total_jpeg_bytes = 0
                for _ in range(count):
                    frame = camera.read_frame()
                    with Image.open(io.BytesIO(frame.jpeg)) as image:
                        image.load()
                        width, height = image.size
                    if last:
                        max_gap = max(max_gap, frame.received_monotonic - last)
                    else:
                        first = frame.received_monotonic
                    last = frame.received_monotonic
                    total_jpeg_bytes += len(frame.jpeg)
            fps = (count - 1) / (last - first) if last > first else 0
            result.put({"frames": count, "width": width, "height": height, "fps": round(fps, 1),
                        "max_frame_gap_ms": round(max_gap * 1000, 1),
                        "mean_jpeg_bytes": round(total_jpeg_bytes / count)})
        except Exception as exc:
            result.put(exc)

    with Car(port) as robot:
        robot.stop()
        reader = threading.Thread(target=receive, daemon=True)
        reader.start()
        timings = []
        deadline = time.monotonic() + 35
        while True:
            start = time.monotonic()
            robot.drive(0, 0)
            timings.append((time.monotonic() - start) * 1000)
            try:
                received = result.get(timeout=0.1)
                break
            except queue.Empty:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Concurrent camera check timed out")
        robot.stop()
        wheel_speeds = robot.wheel_speeds()
    if isinstance(received, Exception):
        raise received
    return {**received, "usb_acks": len(timings), "max_usb_ack_ms": round(max(timings), 1),
            "wheel_cm_s": wheel_speeds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="COM5")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--view", action="store_true", help="Load the service and open video and keyboard windows")
    mode.add_argument("--check", metavar="URL", help="Check Wi-Fi and USB on an already loaded service")
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--resolution", choices=("QQVGA", "QVGA"), default="QVGA")
    parser.add_argument("--quality", type=int, default=40)
    parser.add_argument("--fps", type=int, default=DEFAULT_VIDEO_FPS, metavar="1..25",
                        help="Target limit (default: %(default)s). Actual receive rate varies.")
    args = parser.parse_args()
    if args.check:
        if not 2 <= args.frames <= 100:
            parser.error("--frames must be in 2..100")
        print(json.dumps(check_concurrent(args.port, args.check, args.frames)), flush=True)
        return
    settings = start_wifi_usb(args.port, args.resolution, args.quality, args.fps)
    print(json.dumps(settings, ensure_ascii=False), flush=True)
    if args.view:
        import subprocess
        import webbrowser

        webbrowser.open(settings["url"])
        subprocess.run([sys.executable, str(Path(__file__).with_name("keyboard_control.py")),
                        "--port", args.port, "--reuse-receiver"], check=True)


if __name__ == "__main__":
    main()
