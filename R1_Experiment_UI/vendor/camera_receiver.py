"""On-car USB JPEG capture service. Only STOP, never a motion command."""


def main():
    import car
    import sensor
    import struct
    import time
    from pyb import USB_VCP, delay

    drive = car.drive_close_loop()
    drive.stop()
    try:
        sensor.reset()
        sensor.set_pixformat(sensor.RGB565)
        sensor.set_framesize(sensor.QVGA)  # CAMERA_FRAME_SIZE
        sensor.skip_frames(time=1000)
        sensor_id = sensor.get_id() if hasattr(sensor, "get_id") else -1
        print("CAMERA_INITIALIZED", sensor_id, sensor.width(), sensor.height())
        usb = USB_VCP()
        pending = b""
        frame_id = 0
        while True:
            if not usb.isconnected():
                pending = b""
                delay(10)
                continue
            data = usb.recv(4 - len(pending), timeout=0)
            if not data:
                delay(2)
                continue
            pending += data
            if len(pending) < 4:
                continue
            command, pending = pending, b""
            if command == b"QUIT":
                break
            if command != b"SNAP":
                raise ValueError("Unknown camera request")
            capture_tick = time.ticks_ms()
            img = sensor.snapshot()
            width, height = img.width(), img.height()
            jpeg = img.compress(quality=50)  # CAMERA_JPEG_QUALITY
            frame_id = (frame_id + 1) & 0xFFFFFFFF
            header = struct.pack("<4sHHIII", b"JPG1", width, height,
                                 jpeg.size(), frame_id, capture_tick)
            if usb.send(header, timeout=1000) != len(header):
                raise OSError("Incomplete camera header transfer")
            if usb.send(jpeg, timeout=1500) != jpeg.size():
                raise OSError("Incomplete JPEG transfer")
    finally:
        drive.stop()


if __name__ == "__main__":
    main()
