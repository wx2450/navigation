"""The validated IMGMUX1 transport on the Lab's existing XYZ1 serial owner."""

from collections import deque
from dataclasses import dataclass
from struct import Struct
from time import monotonic_ns
from zlib import crc32

from motion import XYZCar
from pc_car import CarConnectionError, DriveInterrupted


CONTROL, IMAGE = 1, 2
HEADER = Struct('<BBHI16s')
IMAGE_META = Struct('<IIHHIII')
CRC = Struct('<I')
CHUNK = 512
MAX_JPEG = 64 * 1024
MAX_RECORD = 567  # 564 decoded bytes plus at most 3 COBS code bytes
SLICE_TIMEOUT_NS = 300_000_000


class UsbVideoError(CarConnectionError):
    def __init__(self, message, sample=None):
        super().__init__(message)
        self.sample = sample


def decode_record(encoded):
    decoded = bytearray()
    position = 0
    while position < len(encoded):
        length = encoded[position]
        end = position + length
        if not length or end > len(encoded):
            raise UsbVideoError('USB 记录的 COBS 边界无效', encoded)
        decoded.extend(encoded[position + 1:end])
        position = end
        if length != 255 and position < len(encoded):
            decoded.append(0)
    if len(decoded) < HEADER.size + CRC.size:
        raise UsbVideoError('USB 记录不完整', encoded)
    body = bytes(decoded[:-CRC.size])
    if crc32(body) != CRC.unpack_from(decoded, len(body))[0]:
        raise UsbVideoError('USB 记录 CRC32 不符', encoded)
    version, kind, size, sequence, token = HEADER.unpack_from(body)
    payload = body[HEADER.size:]
    if (version != 1 or kind not in (CONTROL, IMAGE) or size != len(payload) or not sequence or
            any(value not in b'0123456789abcdef' for value in token)):
        raise UsbVideoError('USB 记录标头无效', encoded)
    if kind == CONTROL and not (0 < size <= 97 and payload.isascii() and payload.endswith(b'\n')):
        raise UsbVideoError('USB 控制回执格式无效', encoded)
    if kind == IMAGE and not IMAGE_META.size < size <= IMAGE_META.size + CHUNK:
        raise UsbVideoError('USB 图像分片长度无效', encoded)
    return kind, sequence, token, payload


@dataclass(frozen=True)
class UsbFrame:
    jpeg: bytes
    camera_id: int
    camera_ticks_ms: int
    requested_ns: int
    received_ns: int


class UsbVideoCar(XYZCar):
    """Only the owning Lab worker calls this connection, including image polling."""

    def __init__(self, port, *, transport=None):
        self._mixed = False
        self.interrupt_requested = None
        self.stats = dict(fragments=0, frames=0, aborted_frames=0, discarded_fragments=0,
                          skipped_camera_frames=0, peak_assembly_bytes=0, max_inflight_image_requests=0)
        self._wire_packet = bytearray()
        self._wire_discard = False
        self._replies = deque()
        self._late_control = None
        self._saved_error = None
        self._pending_slice = None
        self._credit = 0
        self._frame_id = 0
        self._possible_skips = 0
        self._frame_meta = None
        self._frame_started = None
        self._jpeg = bytearray()
        self._complete = None
        self.motion_image_max_ms = None
        self._stop_confirmed = False
        super().__init__(port, transport=transport, priority_stop=True)

    def stop(self):
        self._stop_confirmed = False
        super().stop()
        self._stop_confirmed = True

    def renew_stopped_session(self, port):
        """Transfer this same open transport to a fresh, disarmed protocol token.

        Lab must already have revoked authority and received STOP. HELLO replies
        are plain ASCII, so they must use a clean client rather than mixed COBS.
        No port reopen, RAM load, grant or DRIVE happens here.
        """
        if self._closed or not self._stop_confirmed or self._saved_error is not None:
            raise UsbVideoError('更新USB观察会话需要已确认STOP且没有封包错误')
        replacement = type(self)(port, transport=self._serial)
        replacement.stats.update(self.stats)
        self._closed = True  # Ownership transfers; closing the old client must not close the link.
        return replacement

    def enable_video(self):
        self._sequence += 1
        key = f'{self._token} {self._sequence}'
        self._exchange('IMGMUX1 '+key, 'MUX1 '+key)
        self._mixed = True

    def require_motion_profile(self, frame_max_ms=200):
        self._sequence += 1
        key = f'{self._token} {self._sequence}'
        fields = self._exchange('MOTCAP '+key, 'MOTION '+key, prefix=True).split()[3:]
        if (len(fields) not in (1, 2) or fields[0] != '1' or
                len(fields) == 2 and fields[1] not in ('200', '300')):
            raise UsbVideoError('USB运动图龄能力回执无效')
        # Older audited RAM advertises version 1 without an age field: 200ms.
        self.motion_image_max_ms = int(fields[1]) if len(fields) == 2 else 200
        if frame_max_ms > self.motion_image_max_ms:
            raise UsbVideoError(f'车端图龄上限{self.motion_image_max_ms}ms，需加载{frame_max_ms}ms RAM')
        return self.motion_image_max_ms

    def motion_diagnostics(self):
        self._sequence += 1
        key = f'{self._token} {self._sequence}'
        active, reason, *numbers = self._exchange('MOTSTAT '+key, 'MSTAT '+key, prefix=True).split()[3:]
        fields = ('drive_sequence', 'age_from_drive_ms', 'lease_ms', 'driver_stop_call_ms',
                  'capture_step_peak_ms')
        return {'active':active == '1', 'reason':reason, **dict(zip(fields, map(int, numbers), strict=True))}

    def _emergency_close(self):
        if not self._mixed:
            super()._emergency_close()
        # In mixed mode the Lab owner revokes before sending a typed STOP and closing.

    def _write(self, line):
        payload = (line+'\n').encode('ascii')
        if self._serial.write(payload) != len(payload):
            raise UsbVideoError('USB 请求未完整写出')

    def _read_packets(self):
        # The serial read timeout is 5 ms. A device can owe one image and one control reply.
        data = self._serial.read(max(1, min(1024, self._serial.in_waiting)))
        for value in data:
            if value == 0:
                if self._wire_packet:
                    encoded = bytes(self._wire_packet)
                    try:
                        self._replies.append(decode_record(encoded))
                    except UsbVideoError as error:
                        self._replies.append(error)
                    self._wire_packet.clear()
                self._wire_discard = False
            elif not self._wire_discard:
                if len(self._wire_packet) == MAX_RECORD:
                    self._replies.append(UsbVideoError('USB 记录超过线包上限', bytes(self._wire_packet)))
                    self._wire_packet.clear()
                    self._wire_discard = True
                else:
                    self._wire_packet.append(value)
            if len(self._replies) > 3:
                self._replies.clear()
                raise UsbVideoError('USB 返回了超出在途请求数的记录')

    def _poll_reply(self, *, stopping=False):
        if not self._replies:
            self._read_packets()
        if not self._replies:
            return None
        reply = self._replies.popleft()
        if isinstance(reply, UsbVideoError):
            if not stopping:
                raise reply
            # Keep reading for the matched STOP receipt. The next ordinary request fails closed.
            self._saved_error = reply
            return None
        if reply[2] != self._token.encode('ascii'):
            error = UsbVideoError('USB 回包来自另一会话')
            if not stopping:
                raise error
            self._saved_error = error
            return None
        return reply

    def _accept_slice(self, sequence, payload):
        pending = self._pending_slice
        if not pending or sequence != pending[0]:
            raise UsbVideoError('USB 图像回包与在途请求不匹配', payload)
        self._pending_slice = None
        self._credit = sequence
        self.stats['fragments'] += 1
        camera_id, ticks, width, height, total, offset, check = IMAGE_META.unpack_from(payload)
        meta = (camera_id, ticks, total, check)
        chunk = payload[IMAGE_META.size:]
        if (width, height) != (320, 240) or not 4 <= total <= MAX_JPEG or camera_id == 0:
            raise UsbVideoError('USB 图像分辨率、长度或帧序号无效', payload)
        if offset == 0:
            if self._frame_meta is not None or camera_id <= self._frame_id:
                raise UsbVideoError('USB 图像重复或缺少尾片', payload)
            if self._frame_id and camera_id != self._frame_id+1:
                skipped = camera_id-self._frame_id-1
                if skipped > self._possible_skips:
                    raise UsbVideoError('USB 图像帧序号跳变', payload)
                self.stats['skipped_camera_frames'] += skipped
            self._possible_skips = 0
            self._frame_id = camera_id
            self._frame_meta = meta
            self._frame_started = pending[1]
        if self._frame_meta != meta or offset != len(self._jpeg) or offset+len(chunk) > total:
            raise UsbVideoError('USB 图像缺片或分片偏移无效', payload)
        self._jpeg.extend(chunk)
        self.stats['peak_assembly_bytes'] = max(self.stats['peak_assembly_bytes'], len(self._jpeg))
        if len(self._jpeg) == total:
            jpeg = bytes(self._jpeg)
            if crc32(jpeg) != check or not jpeg.startswith(b'\xff\xd8') or not jpeg.endswith(b'\xff\xd9'):
                raise UsbVideoError('USB 整帧 CRC32 或 JPEG 起止标记无效', jpeg)
            self._complete = UsbFrame(jpeg, camera_id, ticks, self._frame_started, monotonic_ns())
            self.stats['frames'] += 1
            self._frame_meta = None
            self._jpeg.clear()

    def _cancel_image(self):
        pending = self._pending_slice
        if self._frame_meta or pending:
            self.stats['aborted_frames'] += 1
        if pending and self._frame_meta is None:
            # A just-started capture may finish on the board before STOP is serviced.
            self._possible_skips += 1
        self._pending_slice = None
        self._credit = 0
        self._frame_meta = self._complete = None
        self._jpeg.clear()
        return pending[0] if pending else None

    def _exchange(self, command, expected, timeout=0.25, prefix=False, *, interrupt=None, written=None):
        if command.startswith(('DRIVE_XY ', 'DRIVE ', 'SPEED ')):
            self._stop_confirmed = False
        if not self._mixed:
            return super()._exchange(command, expected, timeout, prefix, interrupt=interrupt, written=written)
        if self._closed:
            raise UsbVideoError('USB 连接已关闭')
        stopping = command.startswith('STOP ')

        def interrupted():
            return not stopping and ((interrupt and interrupt()) or
                                     (self.interrupt_requested and self.interrupt_requested()))

        if self._saved_error and not stopping:
            raise self._saved_error
        if interrupted():
            raise DriveInterrupted()
        cancelled = self._cancel_image() if stopping else None
        sequence = self._sequence
        deadline = monotonic_ns() + int(timeout * 1e9)
        self._write(command)
        if not stopping:
            self._late_control = sequence
        if written:
            written()
        while monotonic_ns() < deadline:
            if interrupted():
                raise DriveInterrupted()
            reply = self._poll_reply(stopping=stopping)
            if reply is None:
                continue
            kind, number, _, payload = reply
            if stopping and kind == IMAGE and number == cancelled:
                self.stats['discarded_fragments'] += 1
                cancelled = None
                continue
            if stopping and kind == CONTROL and number == self._late_control:
                self._late_control = None
                continue
            if kind == IMAGE and not stopping:
                self._accept_slice(number, payload)
                continue
            if kind != CONTROL or number != sequence:
                raise UsbVideoError('USB 控制回执无法关联到当前请求', payload)
            line = payload.decode('ascii').strip()
            if line == expected or (prefix and line.startswith(expected+' ')):
                self._late_control = None
                return line
            raise UsbVideoError(f'USB 控制回执内容不符: {line}', payload)
        raise UsbVideoError('USB 控制回执超时')

    def in_flight_image(self):
        """Report the current receive stage before a STOP clears the transfer."""
        pending_sequence, request_ns = self._pending_slice or (None, None)
        return {'stage': ('jpeg_in_progress' if self._frame_meta else
                          'waiting_first_fragment' if self._pending_slice else 'idle'),
                'pending_sequence': pending_sequence, 'pending_request_ns':request_ns,
                'first_request_ns':self._frame_started if self._frame_meta else request_ns,
                'jpeg_bytes_received':len(self._jpeg),
                'expected_jpeg_bytes':self._frame_meta[2] if self._frame_meta else None}

    def video_step(self):
        """Advance one slice. Never wait for a whole frame or pipeline a second request."""
        if self._saved_error:
            raise self._saved_error
        if self.interrupt_requested and self.interrupt_requested():
            return None
        if self._complete is not None:
            result, self._complete = self._complete, None
            return result
        if self._pending_slice is None:
            self._sequence += 1
            stamp = monotonic_ns()
            self._pending_slice = (self._sequence, stamp)
            self._write(f'IMGNEXT {self._token} {self._sequence} {self._credit}')
            self.stats['max_inflight_image_requests'] = 1
        elif monotonic_ns()-self._pending_slice[1] >= SLICE_TIMEOUT_NS:
            raise UsbVideoError('USB 图像分片超时', bytes(self._jpeg) or bytes(self._wire_packet))
        reply = self._poll_reply()
        if reply is not None:
            kind, sequence, _, payload = reply
            if kind != IMAGE:
                raise UsbVideoError('USB 图像请求收到非图像回包', payload)
            self._accept_slice(sequence, payload)
        result, self._complete = self._complete, None
        return result
