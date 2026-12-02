"""Exercise the real Lab USB path against the exact previously tested RAM protocol."""

from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, monotonic_ns, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from test_lab import BASELINE, Drive, Lab, dispatch, jsonl, until
from motion import Authority, Scope
from ram_loader import usb_video_source
from usb_video import IMAGE, IMAGE_META, UsbVideoCar, UsbVideoError, decode_record


def board_definitions():
    names = {}
    exec(compile(usb_video_source().rsplit('\nrun_usb_bench()', 1)[0], '<USB board loopback>', 'exec'), names)
    return names


class Wire:
    def __init__(self, names, *, simulated_drive=False):
        self.names = names
        self.incoming = bytearray()
        self.outgoing = bytearray()
        self.held = None
        self.fault = None
        self.closed = self.disconnected = False
        self.dtr = True
        self.commands = []
        self.drive = Drive()
        clock = SimpleNamespace(ticks_ms=lambda:monotonic_ns()//1_000_000 % 2**30, ticks_diff=lambda a,b:a-b)
        self.board = names['UsbVideoBench'](self.drive, self, clock, self.snapshot)
        self.simulated_drive = simulated_drive
        fixture = BASELINE/'assets'/'fixtures'/'map_views'/'left_offset.png'
        with Image.open(fixture) as image:
            buffer = BytesIO()
            image.convert('RGB').save(buffer, format='JPEG')
        self.jpeg = buffer.getvalue()

    def snapshot(self):
        sleep(.02)
        data = self.jpeg
        if self.fault == 'truncated':
            self.fault = None
            data = data[:-2]
        elif self.fault == 'jpeg':
            self.fault = None
            data = b'\xff\xd8invalid decoder input\xff\xd9'
        return SimpleNamespace(compress=lambda **_:SimpleNamespace(size=lambda:len(data), bytearray=lambda:bytearray(data)))

    @staticmethod
    def take(queue, size):
        chunk = bytes(queue[:size])
        del queue[:size]
        return chunk

    @property
    def in_waiting(self):
        if self.disconnected:
            raise OSError('fixture COM detached')
        return len(self.outgoing)

    def read(self, size):
        if not self.in_waiting:
            sleep(.001)
        return self.take(self.outgoing, size)

    def reset_input_buffer(self):
        self.outgoing.clear()

    def reset_output_buffer(self):
        self.incoming.clear()

    def isconnected(self):
        return not self.disconnected

    def recv(self, size, *, timeout):
        return self.take(self.incoming, size)

    def send(self, data, *, timeout):
        if data.startswith(b'\0'):
            kind, sequence, token, payload = decode_record(data[1:-1])
            if kind == IMAGE and self.fault == 'hold':
                self.held = bytes(data)
                self.fault = None
                return len(data)
            if kind == IMAGE and self.fault == 'missing' and IMAGE_META.unpack_from(payload)[5] > 0:
                self.fault = None
                return len(data)
            if kind == IMAGE and self.fault == 'crc':
                self.fault = None
                original = self.names['_crc32']
                try:
                    self.names['_crc32'] = lambda body:original(body)^0x80
                    data = self.names['_record'](kind, sequence, token.decode(), payload)
                finally:
                    self.names['_crc32'] = original
        self.outgoing.extend(data)
        return len(data)

    def write(self, data):
        if self.disconnected:
            raise OSError('fixture COM detached')
        self.commands.append(data)
        if data.startswith(b'STOP ') and self.held:
            self.outgoing.extend(self.held)
            self.held = None
        if self.simulated_drive and data.startswith(b'DRIVE_XY '):
            words = data.split()
            self.drive.move_close_loop(*map(float, words[3:6]))
            self.send(self.names['_record'](1, int(words[2]), words[1].decode(),
                                           b'OK '+b' '.join(words[1:3])+b'\n'), timeout=5)
        else:
            self.incoming.extend(data)
            while self.incoming and not self.disconnected:
                self.board.poll()
        return len(data)

    def close(self):
        self.closed = True
        self.board.close()


@contextmanager
def lab_on_usb(root, devices):
    lab = Lab(root, road_follow_mode=True)
    with (patch.object(lab.hardware, 'acquire'), patch.object(lab, 'devices', return_value=[{'com':'virtual'}]),
          patch('lab_service.UsbVideoCar', side_effect=lambda port:UsbVideoCar(port, transport=next(devices)))):
        try:
            yield lab
        finally:
            lab.close()


def connect(lab):
    return dispatch(lab, 'connect', {'usb_video':True, 'site_confirmed':True, 'motors_isolated':True})


class UsbVideoTest(unittest.TestCase):
    def test_stop_overtakes_one_unread_slice_and_xyz_mapping_still_uses_typed_responses(self):
        wire = Wire(board_definitions(), simulated_drive=True)
        with UsbVideoCar('virtual', transport=wire) as car:
            car.enable_xyz()
            car.enable_video()
            wire.fault = 'hold'
            self.assertIsNone(car.video_step())
            self.assertIsNotNone(wire.held)
            car.stop()
            self.assertEqual(car.stats['discarded_fragments'], 1)
            frame = until(car.video_step)
            self.assertEqual(frame.jpeg, wire.jpeg)
            self.assertEqual(car.drive_xyz((.012,0,.05),(1,-1,-1),200)[0], 0)
            self.assertEqual(wire.drive.history[-1][:2], (0, 1.2))
            self.assertEqual(car.wheel_speeds(), (1.2,)*4)
            car.stop()

    def test_corrupt_slice_during_status_keeps_port_open_for_matched_stop(self):
        wire = Wire(board_definitions())
        with UsbVideoCar('virtual', transport=wire) as car:
            car.enable_xyz()
            car.enable_video()
            wire.fault = 'hold'
            self.assertIsNone(car.video_step())
            packet = bytearray(wire.held)
            packet[2] ^= 0x80
            wire.outgoing.extend(packet)
            wire.held = None
            with self.assertRaisesRegex(UsbVideoError, 'CRC32'):
                car.wheel_speeds()
            self.assertFalse(wire.closed)
            car.stop()

    def test_incomplete_crc_and_decoder_faults_stop_and_never_publish_a_new_frame(self):
        for fault, message in (('missing','分片超时'), ('crc','CRC32'), ('truncated','JPEG'), ('jpeg','')):
            with self.subTest(fault=fault), TemporaryDirectory() as root:
                wire = Wire(board_definitions())
                with lab_on_usb(root, iter([wire])) as lab:
                    connect(lab)
                    lab.start_recording({'name':'usb_fixture', 'data_origin':'software_loopback'})
                    good = until(lab.get_frame)
                    wire.fault = fault
                    until(lambda:lab.usb_state['phase']=='fault')
                    self.assertIn(message, lab.stream_error)
                    self.assertIsNone(lab.get_frame(good['meta']['frame_id']))
                    self.assertFalse(lab.status()['frame_fresh'])
                    self.assertIsNone(lab.motion.snapshot()['scope'])
                    until(lambda:any(row.get('event')=='stop_acknowledged' and
                                     row.get('reason') in ('USB_FAULT','USB_VIDEO_DECODE_FAULT')
                                     for row in lab.recent_events()))
                    self.assertFalse(any(row.startswith(b'DRIVE') for row in wire.commands))

    def test_disconnect_reconnect_clears_frames_and_authority_and_uses_new_session(self):
        first, second = (Wire(board_definitions()) for _ in range(2))
        with TemporaryDirectory() as root, lab_on_usb(root, iter([first,second])) as lab:
            original = connect(lab)
            lab.start_recording({'name':'usb_session', 'data_origin':'software_loopback'})
            previous = until(lab.get_frame)
            self.assertEqual(previous['meta']['pre_rotation_deg'], 180)
            self.assertEqual(previous['meta']['source'], 'car_usb')
            self.assertLess(previous['meta']['capture_requested_ns'], previous['meta']['received_ns'])
            self.assertIsNone(previous['meta']['camera_exposure_ns'])
            with self.assertRaisesRegex(ValueError, '不能建立运动授权'):
                lab.grant({})
            lab.motion.grant(Scope('virtual only', 'bench', monotonic()+3, (.02,0,.1), (1,-1,-1),
                                   .5, 'fixture', ('manual',)))
            lab.motion.claim('manual')
            first.disconnected = True
            until(lambda:lab.usb_state['phase']=='fault')
            self.assertIsNone(lab.motion.snapshot()['owner'])
            self.assertIsNone(lab.motion.snapshot()['scope'])
            self.assertIsNone(lab.get_frame())
            new = connect(lab)
            self.assertNotEqual(original['stream'], new['stream'])
            fresh = until(lab.get_frame)
            self.assertEqual(fresh['meta']['stream'], new['stream'])
            self.assertNotEqual(first.commands[0], second.commands[0])
            self.assertFalse(any(line.startswith(b'DRIVE') for line in second.commands))
            self.assertIsNone(lab.motion.snapshot()['scope'])
            result = lab.stop_recording()
            frames=jsonl(Path(result['path'])/'frames.jsonl')
            self.assertEqual({row['stream'] for row in frames}, {original['stream'],new['stream']})

    def test_duplicate_skipped_frame_and_wrong_offset_raise_before_publish(self):
        wire = Wire(board_definitions())
        with UsbVideoCar('virtual', transport=wire) as car:
            car.enable_xyz()
            car.enable_video()
            first = until(car.video_step)
            self.assertIsNotNone(first)
            saved=wire.board.frame_id
            for frame_id in (saved-1,saved+1):
                wire.board.frame_id=frame_id
                with self.assertRaisesRegex(UsbVideoError, 'USB 图像'):
                    until(car.video_step)
                car.stop()
            valid, request = wire.board.image(car._sequence+1, 0), monotonic_ns()
            car._pending_slice = (car._sequence+1, request)
            with self.assertRaisesRegex(UsbVideoError, '缺片'):
                sample=bytearray(valid)
                sample[16:20]=(512).to_bytes(4,'little')
                car._accept_slice(car._sequence+1, bytes(sample))

    def test_usb_freshness_uses_request_start_before_image_arrival(self):
        authority = Authority(lambda *_:None, road_frame_max_ns=200_000_000)
        authority.grant(Scope('virtual', 'road_follow', monotonic()+3, (.02,0,.1), (1,-1,-1),
                              .5, 'fixture', ('navigation',)))
        token=authority.claim('navigation')
        now=monotonic_ns()
        with self.assertRaisesRegex(ValueError, '近期实车新帧'):
            authority.command(token, (.01,0,0), .4,
                              visual_frame={'source':'car_usb','received_ns':now,
                                            'capture_requested_ns':now-201_000_000})
