"""RAM-only stationary USB bench. The motor interface exposes STOP and readback only."""

import struct

try:
    from ubinascii import crc32 as _crc32
except ImportError:
    def _crc_table():
        table = []
        for value in range(256):
            for _ in range(8):
                value = (value >> 1) ^ (0xedb88320 if value & 1 else 0)
            table.append(value)
        return tuple(table)

    _CRC_TABLE = _crc_table()

    def _crc32(data):
        crc = 0xffffffff
        for value in data:
            crc = (crc >> 8) ^ _CRC_TABLE[(crc ^ value) & 255]
        return crc ^ 0xffffffff


def _record(kind, seq, token, payload):
    body = struct.pack('<BBHI16s', 1, kind, len(payload), seq, token.encode('ascii')) + payload
    body += struct.pack('<I', _crc32(body) & 0xffffffff)
    encoded = bytearray([0, 0])
    code = 1
    for value in body:
        if value:
            encoded.append(value)
        if not value or len(encoded) - code == 255:
            encoded[code] = len(encoded) - code
            code = len(encoded)
            encoded.append(0)
    encoded[code] = len(encoded) - code
    encoded.append(0)
    return encoded


class StoppedDrive:
    def __init__(self, drive):
        self.drive = drive

    def stop(self):
        self.drive.stop()

    def get_motor_speed(self, index):
        return self.drive.get_motor_speed(index)


class UsbVideoBench:
    def __init__(self, drive, usb, clock, snapshot):
        self.receiver = XYZReceiver(StoppedDrive(drive), clock.ticks_diff)
        self.usb = usb
        self.clock = clock
        self.snapshot = snapshot
        self.decoder = LineDecoder()
        self.frame_id = 0
        self.stats = [0, 0, 0, 0]  # maximum snapshot, compression, image CRC, USB write
        self.enabled = False
        self.discard_image()

    def discard_image(self):
        self.jpeg = None
        self.offset = 0
        self.credit = 0

    def close(self):
        self.receiver.disconnect()
        self.decoder.clear()
        self.enabled = False
        self.discard_image()

    def timing(self, slot, start):
        elapsed = self.clock.ticks_diff(self.clock.ticks_ms(), start)
        self.stats[slot] = max(self.stats[slot], elapsed)

    def reply(self, payload):
        start = self.clock.ticks_ms()
        complete = self.usb.send(payload, timeout=5) == len(payload)
        if not complete:
            self.close()
        self.timing(3, start)
        return complete

    def image(self, sequence, acknowledged):
        if not self.enabled or acknowledged != self.credit:
            raise ValueError('Invalid image credit')
        if self.jpeg is None:
            self.ticks = self.clock.ticks_ms()
            frame = self.snapshot()
            self.timing(0, self.ticks)
            start = self.clock.ticks_ms()
            compressed = frame.compress(quality=50)
            self.timing(1, start)
            if not 4 <= compressed.size() <= 65536:
                raise ValueError('JPEG too large')
            self.jpeg = bytes(compressed.bytearray() if hasattr(compressed,'bytearray') else memoryview(compressed))
            if len(self.jpeg) != compressed.size():
                raise ValueError('JPEG buffer not exact')
            start = self.clock.ticks_ms()
            self.jpeg_crc = _crc32(self.jpeg) & 0xffffffff
            self.timing(2, start)
            self.frame_id += 1
            self.offset = 0
        total = len(self.jpeg)
        start = self.offset
        stop = min(total, start+512)
        payload = struct.pack('<IIHHIII', self.frame_id, self.ticks, 320, 240, total, start,
                              self.jpeg_crc) + self.jpeg[start:stop]
        self.offset = stop
        self.credit = sequence
        if stop == total:
            self.jpeg = None
        return payload

    def handle(self, line):
        if line is None:
            raise ValueError('Invalid command line')
        words = line.decode('ascii').split()
        command = words[0] if words else None
        if command == 'HELLO' and len(words) == 2:
            self.enabled = False
            self.discard_image()
            self.reply(self.receiver.handle(line, self.clock.ticks_ms()))
            return
        if command not in ('CAPS', 'STATUS', 'STOP', 'IMGMUX1', 'IMGNEXT', 'IMGSTAT'):
            raise ValueError('Bench motion lock')
        if len(words) != (4 if command=='IMGNEXT' else 3):
            raise ValueError('Invalid command fields')
        token, sequence = words[1], int(words[2])
        if token != self.receiver.session or not self.receiver.sequence < sequence <= 0xffffffff:
            raise ValueError('Invalid command session')
        if command == 'IMGMUX1':
            if self.enabled:
                raise ValueError('Mode already enabled')
            self.receiver.sequence = sequence
            self.enabled = self.reply(('MUX1 %s %d\n' % (token,sequence)).encode('ascii'))
            return
        if command == 'IMGNEXT':
            self.receiver.sequence = sequence
            self.reply(_record(2,sequence,token,self.image(sequence,int(words[3]))))
            return
        if command == 'IMGSTAT':
            self.receiver.sequence = sequence
            reply = ('IMGSTAT %s %d %s\n' % (token,sequence,' '.join(map(str,self.stats)))).encode('ascii')
        else:
            reply = self.receiver.handle(line, self.clock.ticks_ms())
            if command=='STOP':
                self.discard_image()
        self.reply(_record(1,sequence,token,reply) if self.enabled else reply)

    def poll(self):
        if not self.usb.isconnected():
            if self.receiver.session is not None or self.decoder.buffer or self.decoder.discard:
                self.close()
            return
        data = self.usb.recv(64, timeout=0)
        if not data:
            return
        lines = self.decoder.feed(data)
        # A STOP received with an image request takes precedence over capture.
        if len(lines)==2 and all(lines):
            if lines[0].startswith(b'IMGNEXT ') and lines[1].startswith(b'STOP '):
                lines = lines[1:]
        try:
            for line in lines:
                self.handle(line)
        except (ValueError, OSError, TypeError):
            self.close()
            print('USB_BENCH_PROTOCOL_OR_CAPTURE_FAILURE')


def run_usb_bench():
    import car
    import sensor
    import time
    from pyb import USB_VCP, delay

    drive = car.drive_close_loop()
    drive.stop()
    try:
        sensor.reset()
        sensor.set_pixformat(sensor.RGB565)
        sensor.set_framesize(sensor.QVGA)
        sensor.skip_frames(time=600)
        bench = UsbVideoBench(drive, USB_VCP(), time, sensor.snapshot)
        print('USB_BENCH_READY', sensor.get_id(), sensor.width(), sensor.height())
        while True:
            bench.poll()
            delay(1)
    finally:
        drive.stop()
