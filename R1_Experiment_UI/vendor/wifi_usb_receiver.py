"""On-car entry point. The loader prepends the existing USB control classes."""


VIDEO_STEP_LIMIT_MS = 175


def video_step(control, clock, operation, *args, **kwargs):
    control.poll()
    now = clock.ticks_ms()
    receiver = control.receiver
    if receiver.active and clock.ticks_diff(now, receiver.updated) >= LEASE_MS - VIDEO_STEP_LIMIT_MS:
        return None
    result = operation(*args, **kwargs)
    if clock.ticks_diff(clock.ticks_ms(), now) > VIDEO_STEP_LIMIT_MS:
        control.close()
        raise RuntimeError("Wi-Fi video step exceeded its timing budget")
    control.poll()
    return result


def configure_station(wifi, credentials):
    ssid, password = credentials
    previous = wifi.get_SSID(), wifi.get_password(), wifi.get_mode()
    try:
        wifi.set_mode(ssid, password, "STA")
        address = wifi.get_IP_address()
        if not wifi.get_STA_connect_state() or not address or address == "None":
            raise RuntimeError("ESP32 did not get an IP address")
    except Exception:
        if previous[0] and previous[2] in ("AP", "STA"):
            try:
                wifi.set_mode(*previous)
            except Exception:
                pass
        raise RuntimeError("WIFI_USB_JOIN_FAILED")


def run_wifi_usb(resolution, quality, fps, station=None):
    import car
    import esp32
    import json
    import sensor
    import time
    from pyb import USB_VCP, delay

    control = UsbControl(car.drive_close_loop(), USB_VCP(), time)
    try:
        print("WIFI_USB_INITIALIZING")
        wifi = esp32.wifi_video_stream()
        if station is not None:
            configure_station(wifi, station)
        address = wifi.get_IP_address()
        if not address or address == "None":
            raise RuntimeError("ESP32 connected without an IP address; configure its AP or STA mode")
        sensor.reset()
        sensor.set_pixformat(sensor.RGB565)
        sensor.set_framesize(getattr(sensor, resolution))
        sensor.skip_frames(time=600)
        print("WIFI_USB_READY " + json.dumps({"mode": wifi.get_mode(), "ssid": wifi.get_SSID(),
                    "url": address, "width": sensor.width(), "height": sensor.height()}))

        period = 1000 // fps
        next_frame = time.ticks_ms()
        while True:
            control.poll()
            now = time.ticks_ms()
            if time.ticks_diff(now, next_frame) >= 0:
                next_frame = time.ticks_add(now, period)
                frame = video_step(control, time, sensor.snapshot)
                if frame is not None:
                    video_step(control, time, wifi.display, frame, quality=quality)
            delay(3)
    finally:
        control.close()
