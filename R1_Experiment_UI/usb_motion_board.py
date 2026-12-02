"""Motion extension appended to the audited IMGMUX1 RAM script."""

USB_MOTION_IMAGE_MAX_MS = 300
USB_MOTION_CAPTURE_BUDGET_MS = 45
USB_MOTION_FRAGMENT_BUDGET_MS = 10


class UsbMotion(UsbVideoBench):
    def __init__(self, drive, usb, clock, snapshot, frame_available, keep_camera_running=False):
        super().__init__(drive, usb, clock, snapshot)
        self.receiver = XYZReceiver(drive, clock.ticks_diff)
        self.frame_available = frame_available
        self.keep_camera_running = keep_camera_running
        self.pending_image = None
        self.delivered = None
        self.command_image_ticks = None
        self.drive_sequence = 0
        self.last_stop = ('NONE', 0, 0, 0, 0)
        self.capture_step_peak_ms = 0
        self.retired_stop = None
        self.last_protocol_error = None

    def _motion(self):
        receiver = self.receiver
        if receiver.active:
            return self.drive_sequence, receiver.updated, receiver.xyz_ttl

    def _record_stop(self, reason, motion, started):
        if motion:
            sequence, updated, ttl = motion
            self.last_stop = (reason, sequence, self.clock.ticks_diff(started, updated), ttl,
                              self.clock.ticks_diff(self.clock.ticks_ms(), started))

    def _clear_images(self):
        self.pending_image = self.delivered = None
        self.command_image_ticks = None
        self.discard_image()

    def close(self, reason='IO'):
        motion, started = self._motion(), self.clock.ticks_ms()
        token, sequence, mixed = self.receiver.session, self.receiver.sequence, self.enabled
        if token is not None:
            self.retired_stop = ((token, sequence, mixed) if reason in ('IMAGE', 'LEASE', 'VIDEO') else None)
        if reason in ('USB', 'HELLO'):
            self.retired_stop = None
        super().close()
        self._record_stop(reason, motion, started)
        self._clear_images()

    def _guard(self, now):
        if not self.usb.isconnected():
            if self.receiver.session is not None or self.decoder.buffer or self.decoder.discard:
                self.close('USB')
            return False
        receiver = self.receiver
        if receiver.active:
            if self.clock.ticks_diff(now, receiver.updated) >= receiver.xyz_ttl:
                self.close('LEASE')
                return False
            if self.clock.ticks_diff(now, self.command_image_ticks) >= USB_MOTION_IMAGE_MAX_MS:
                self.close('IMAGE')
                return False
        return True

    def handle(self, line):
        if line is None:
            raise ValueError('Invalid command line')
        words = line.decode('ascii').split()
        if len(words) == 2 and words[0] == 'HELLO':
            self.retired_stop = None
            if self.receiver.active:
                self.close('HELLO')
            self._clear_images()
            return super().handle(line)
        if len(words) < 3:
            raise ValueError('Invalid command fields')
        now = self.clock.ticks_ms()
        guarded = self._guard(now)
        command, token, number = words[:3]
        sequence = int(number)
        receiver = self.receiver
        # Expiry still destroys the motion session and video credits. Retain
        # only a STOP-only receipt identity until HELLO/USB disconnect. Never
        # accept a DRIVE/STATUS/image request or revive that expired session.
        if (command == 'STOP' and len(words) == 3 and receiver.session is None
                and self.retired_stop is not None and token == self.retired_stop[0]
                and self.retired_stop[1] < sequence <= 0xffffffff):
            mixed = self.retired_stop[2]
            receiver.drive.stop()
            self.retired_stop = (token, sequence, mixed)
            payload = ('OK ' + token + ' ' + number + '\n').encode('ascii')
            self.reply(_record(1, sequence, token, payload) if mixed else payload)
            return
        if not guarded:
            return
        if token != receiver.session or not receiver.sequence < sequence <= 0xffffffff:
            raise ValueError('Invalid command session')
        if command in ('IMGMUX1', 'IMGSTAT'):
            return super().handle(line)
        if command == 'IMGNEXT':
            if len(words) != 4 or not self.enabled or self.pending_image is not None:
                raise ValueError('Invalid image request')
            credit = int(words[3])
            if credit != self.credit:
                raise ValueError('Invalid image credit')
            receiver.sequence = sequence
            self.pending_image = (sequence, credit, token)
            return
        if command in ('MOTCAP', 'MOTSTAT'):
            if len(words) != 3 or not self.enabled:
                raise ValueError('Motion status requires IMGMUX1')
            receiver.sequence = sequence
            key = token + ' ' + number
            if command == 'MOTCAP':
                result = 'MOTION ' + key + ' 1 ' + str(USB_MOTION_IMAGE_MAX_MS) + '\n'
            else:
                fields = (int(receiver.active),) + self.last_stop + (self.capture_step_peak_ms,)
                result = 'MSTAT ' + key + ' ' + ' '.join(map(str, fields)) + '\n'
            self.reply(_record(1, sequence, token, result.encode('ascii')))
            return
        if command == 'DRIVE_XY':
            if len(words) != 7 or not self.enabled:
                raise ValueError('DRIVE_XY requires IMGMUX1')
            if not self.delivered or self.clock.ticks_diff(now, self.delivered[1]) >= USB_MOTION_IMAGE_MAX_MS:
                self.close('IMAGE')
                return
            image_ticks = self.delivered[1]
            self.delivered = None
        elif command not in ('CAPS', 'STATUS', 'STOP') or len(words) != 3:
            raise ValueError('Invalid motion command')
        previous = self._motion()
        payload = receiver.handle(line, now)
        if payload.startswith(b'ERR'):
            self._record_stop('PROTOCOL', previous, now)
            self.close('PROTOCOL')
            return
        if command == 'DRIVE_XY' and receiver.active:
            self.command_image_ticks = image_ticks
            self.drive_sequence = sequence
        elif command == 'STOP' or command == 'DRIVE_XY':
            self._record_stop('STOP', previous, now)
            self._clear_images()
        self.reply(_record(1, sequence, token, payload) if self.enabled else payload)

    def _send_image(self):
        if self.pending_image is None:
            return
        first = self.jpeg is None
        budget = USB_MOTION_CAPTURE_BUDGET_MS if first else USB_MOTION_FRAGMENT_BUDGET_MS
        now = self.clock.ticks_ms()
        if not self._has_budget(now, budget) or (first and self.receiver.active and not self.frame_available()):
            return
        sequence, credit, token = self.pending_image
        self.pending_image = None
        packet = _record(2, sequence, token, self.image(sequence, credit))
        finished = self.clock.ticks_ms()
        if first:
            duration = self.clock.ticks_diff(finished, now)
            self.capture_step_peak_ms = max(self.capture_step_peak_ms, duration)
            if self.receiver.active and duration > budget:
                self.close('VIDEO')
                return
        if self._guard(finished) and self.reply(packet) and self.jpeg is None:
            self.delivered = (self.frame_id, self.ticks)

    def _has_budget(self, now, budget):
        receiver = self.receiver
        if not receiver.active:
            return True
        return min(receiver.xyz_ttl - self.clock.ticks_diff(now, receiver.updated),
                   USB_MOTION_IMAGE_MAX_MS - self.clock.ticks_diff(now, self.command_image_ticks)) > budget

    def _drain_camera(self):
        # A double buffer can stop DMA if the available image is left unread.
        if not self.keep_camera_running or (self.pending_image is not None and self.jpeg is None):
            return
        now = self.clock.ticks_ms()
        if self._has_budget(now, USB_MOTION_CAPTURE_BUDGET_MS) and self.frame_available():
            self.snapshot()
            elapsed = self.clock.ticks_diff(self.clock.ticks_ms(), now)
            self.capture_step_peak_ms = max(self.capture_step_peak_ms, elapsed)
            if self.receiver.active and elapsed > USB_MOTION_CAPTURE_BUDGET_MS:
                self.close('VIDEO')

    def poll(self):
        try:
            if not self._guard(self.clock.ticks_ms()):
                return
            data = self.usb.recv(64, timeout=0)
            if data:
                # Register requests before producing any JPEG bytes. STOP clears the pending slice.
                for line in self.decoder.feed(data):
                    self.handle(line)
            if self._guard(self.clock.ticks_ms()):
                self._send_image()
            if self._guard(self.clock.ticks_ms()):
                self._drain_camera()
        except Exception as error:
            mixed = self.enabled or bool(self.retired_stop and self.retired_stop[2])
            self.last_protocol_error = (type(error).__name__, str(error))
            self.close('PROTOCOL')
            # Unframed stdout shares USB_VCP with COBS replies on the real
            # board. It must not corrupt the next STOP receipt after a fault.
            if not mixed:
                print('USB_MOTION_FAULT', type(error).__name__, str(error))


def _configure_motion_camera(sensor, clock, delay):
    if not callable(getattr(sensor, 'get_frame_available', None)):
        raise RuntimeError('Camera readiness API unavailable')
    for name, fmt in (('RGB565', sensor.RGB565), ('BAYER', getattr(sensor, 'BAYER', None))):
        if fmt is None:
            continue
        for requested in (3, 2):
            try:
                sensor.set_pixformat(fmt)
                sensor.set_framesize(sensor.QVGA)
                sensor.set_framebuffers(requested)
                sensor.skip_frames(time=300)
                count = sensor.get_framebuffers()
                if count < 2:
                    print('USB_CAMERA_REJECTED', name, requested, count, 'buffer count')
                    continue
                image = sensor.snapshot()
                start, frames = clock.ticks_ms(), 0
                while clock.ticks_diff(clock.ticks_ms(), start) < 240:
                    if sensor.get_frame_available():
                        began = clock.ticks_ms()
                        image = sensor.snapshot()
                        if clock.ticks_diff(clock.ticks_ms(), began) > USB_MOTION_CAPTURE_BUDGET_MS:
                            break
                        frames += 1
                    delay(1)
                if frames < 4 or (image.width(), image.height()) != (320, 240):
                    print('USB_CAMERA_REJECTED', name, requested, count, frames, image.width(), image.height())
                    continue
                if not 4 <= image.compress(quality=50).size() <= 65536:
                    raise RuntimeError('Invalid probe JPEG')
                print('USB_MOTION_CAMERA', name, count, frames)
                return count
            except (AttributeError, ValueError, RuntimeError, MemoryError, OSError) as error:
                print('USB_CAMERA_REJECTED', name, requested, str(error))
    raise RuntimeError('No color QVGA configuration with an available live framebuffer')


def run_usb_motion():
    import car
    import sensor
    import time
    from pyb import USB_VCP, delay

    drive = car.drive_close_loop()
    drive.stop()
    motion = None
    try:
        sensor.reset()
        count = _configure_motion_camera(sensor, time, delay)
        motion = UsbMotion(drive, USB_VCP(), time, sensor.snapshot, sensor.get_frame_available,
                           keep_camera_running=count == 2)
        print('USB_MOTION_READY', sensor.get_id(), sensor.width(), sensor.height())
        while True:
            motion.poll()
            delay(1)
    finally:
        if motion is None:
            drive.stop()
        else:
            motion.close('EXIT')
