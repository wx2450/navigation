"""Optional XYZ1 RAM instrumentation and retry within the existing video/lease limits."""

MAX_PENDING_MS = 30


class TimedXYZReceiver(XYZReceiver):
    def __init__(self, drive, ticks_diff):
        super().__init__(drive, ticks_diff)
        self.video_retry = False
        self.video_epoch = 0
        self.video_stats = [0] * 9

    def handle(self, line, now):
        if not line or not (line.startswith(b'VIDSTAT ') or line.startswith(b'VIDMODE ')):
            return super().handle(line, now)
        self.tick(now)
        try:
            kind, token, number, *args = line.decode('ascii').split()
            sequence = int(number)
            if token != self.session or sequence <= self.sequence or self.active:
                raise ValueError('timing requires a stopped session')
            if kind == 'VIDMODE' and len(args) == 1 and args[0] in ('BASE', 'RETRY'):
                self.video_retry = args[0] == 'RETRY'
                self.video_stats[:] = [0] * len(self.video_stats)
                self.video_epoch += 1
            elif kind != 'VIDSTAT' or args:
                raise ValueError('timing request')
            self.sequence = sequence
            values = ' '.join(str(min(value, 99999)) for value in self.video_stats)
            return ('TIMING ' + token + ' ' + number + ' ' + values + '\n').encode('ascii')
        except (ValueError, UnicodeError):
            self.disconnect()
            return b'ERR protocol\n'


Receiver = TimedXYZReceiver


class VideoSchedule:
    def __init__(self, control, clock, snapshot, display, quality, period):
        self.control, self.clock = control, clock
        self.snapshot, self.display = snapshot, display
        self.quality, self.period = quality, period
        self.receiver = control.receiver
        self.next_frame = clock.ticks_ms()
        self.frame = None
        self.captured = self.capture_started = None
        self.last_sent = None
        self.epoch = self.receiver.video_epoch

    def call(self, operation, count, deferred, peak, *args, **kwargs):
        self.control.poll()
        now = self.clock.ticks_ms()
        if self.epoch != self.receiver.video_epoch:
            self.epoch = self.receiver.video_epoch
            self.next_frame = now
            self.frame = self.last_sent = None
        receiver = self.receiver
        remaining = (receiver.xyz_ttl or LEASE_MS) - self.clock.ticks_diff(now, receiver.updated)
        stats = receiver.video_stats
        if receiver.active and remaining <= VIDEO_STEP_LIMIT_MS:
            stats[deferred] += 1
            return False, None
        result = operation(*args, **kwargs)
        took = self.clock.ticks_diff(self.clock.ticks_ms(), now)
        if took > VIDEO_STEP_LIMIT_MS:
            self.control.close()
            raise RuntimeError('Wi-Fi video step exceeded its timing budget')
        stats[count] += 1
        stats[peak] = max(took, stats[peak])
        self.control.poll()
        return True, result

    def tick(self):
        self.control.poll()
        now = self.clock.ticks_ms()
        if self.clock.ticks_diff(now, self.next_frame) < 0:
            return
        retry = self.receiver.video_retry
        stats = self.receiver.video_stats
        if not retry:
            self.next_frame = self.clock.ticks_add(now, self.period)
        if self.frame is not None and self.clock.ticks_diff(now, self.captured) > MAX_PENDING_MS:
            stats[6] += 1
            self.frame = None
        if self.frame is None:
            called, self.frame = self.call(self.snapshot, 0, 2, 4)
            if not called or self.frame is None:
                return
            self.capture_started, self.captured = now, self.clock.ticks_ms()
        active = self.receiver.active
        sent, _ = self.call(self.display, 1, 3, 5, self.frame, quality=self.quality)
        if sent:
            finished = self.clock.ticks_ms()
            if self.last_sent is not None:
                slot = 7 if active else 8
                stats[slot] = max(stats[slot], self.clock.ticks_diff(finished, self.last_sent))
            self.last_sent = finished
            if retry:
                self.next_frame = self.clock.ticks_add(self.capture_started, self.period)
        if sent or not retry:
            self.frame = None
