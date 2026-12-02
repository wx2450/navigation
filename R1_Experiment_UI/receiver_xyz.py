"""Board extension appended to the audited USB receiver before the Wi-Fi loop."""


class XYZReceiver(Receiver):
    def __init__(self, drive, ticks_diff):
        self.xyz_ttl = 0
        super().__init__(drive, ticks_diff)

    def disconnect(self):
        self.xyz_ttl = 0
        super().disconnect()

    def tick(self, now):
        if self.active and self.xyz_ttl and self.ticks_diff(now, self.updated) >= self.xyz_ttl:
            self.disconnect()
        super().tick(now)

    def handle(self, line, now):
        self.tick(now)
        if line is None or not (line.startswith(b'CAPS ') or line.startswith(b'DRIVE_XY ')):
            result = super().handle(line, now)
            if not self.active or (line and (line.startswith(b'DRIVE ') or line.startswith(b'SPEED '))):
                self.xyz_ttl = 0
            return result
        try:
            command, token, number, *args = line.decode('ascii').split()
            sequence = int(number)
            if token != self.session or sequence <= self.sequence:
                raise ValueError('stale command')
            prefix = token + ' ' + str(sequence) + '\n'
            if command == 'CAPS' and not args:
                self.sequence = sequence
                return ('XYZ1 ' + prefix).encode('ascii')
            if command != 'DRIVE_XY' or len(args) != 4:
                raise ValueError('invalid xyz command')
            lr, fb, turn = map(float, args[:3])
            ttl = int(args[3])
            if not (-20 <= lr <= 20 and -20 <= fb <= 20 and -90 <= turn <= 90 and 40 <= ttl <= 240):
                raise ValueError('xyz vector outside receiver bounds')
            if lr or fb or turn:
                self.drive.move_close_loop(lr, fb, turn)
                self.active = True
                self.updated = now
                self.xyz_ttl = ttl
            else:
                self.drive.stop()
                self.active = False
                self.xyz_ttl = 0
            self.sequence = sequence
            return ('OK ' + prefix).encode('ascii')
        except (ValueError, UnicodeError):
            self.disconnect()
            return b'ERR protocol\n'


Receiver = XYZReceiver
