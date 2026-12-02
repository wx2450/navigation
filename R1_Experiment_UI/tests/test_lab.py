import hashlib
from email.message import Message
from io import BytesIO
from pathlib import Path
import sys
import tempfile
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

from lab_common import BASELINE, json_data, read_json, save_json
from lab_api import dispatch
from lab_service import Lab, stream_url
from hardware_owner import HardwareOwner
from main import export, review
from motion import Authority, Scope, XYZCar
from ram_loader import xyz_source
from recording import jsonl
from test_usb_control import Clock, Drive, Loopback, TOKEN
import wifi_camera
from V10_REAL.planner import plan
from V10_REAL.vision import Reader


def until(predicate, timeout=4):
    deadline = monotonic()+timeout
    while monotonic() < deadline:
        result = predicate()
        if result:
            return result
        sleep(.02)
    raise AssertionError('Timed out waiting for observation')


class AuthorityTest(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.authority = Authority(lambda kind, state: self.events.append((kind, state)))
        self.scope = Scope('offline test only', 'bench', monotonic()+3, (.03, .02, .1), (1, -1, -1), .4, 'fixture',
                           ('codex','manual','navigation'))

    def test_disarmed_and_authority_priority(self):
        with self.assertRaises(ValueError):
            self.authority.claim('manual')
        self.authority.grant(self.scope)
        token = self.authority.claim('codex')
        self.authority.command(token, (0,.01,0), .3)
        manual = self.authority.claim('manual')
        self.assertIsNone(self.authority.snapshot()['pending'])
        self.assertTrue(any(row.get('reason') == 'HIGHER_PRIORITY_TAKEOVER' for _, row in self.events))
        for stale in (token, None):
            with self.assertRaises(ValueError):
                self.authority.command(stale, (0,0,.01), .3)
        self.authority.release(manual)
        self.assertIsNone(self.authority.snapshot()['owner'])

    def test_limit_invalid_and_stale(self):
        self.authority.grant(self.scope)
        token = self.authority.claim('codex')
        for body, length in (((.03,.02,0), .3), ((0,0,float('nan')), .3), ((0,0,.05), .41)):
            with self.assertRaises(ValueError):
                self.authority.command(token, body, length)
        self.authority.command(token, (0,0,.05), .4)
        self.assertIsNone(self.authority.snapshot(fault='VISION_NOT_FRESH')['scope'])
        self.assertEqual(self.authority.snapshot()['reason'], 'VISION_NOT_FRESH')

    def test_duration_zero_and_explicit_stop(self):
        self.authority.grant(self.scope)
        token = self.authority.claim('manual')
        self.authority.command(token, (0,.01,0), .05)
        sleep(.06)
        self.assertIsNone(self.authority.snapshot()['pending'])
        self.assertEqual(self.authority.snapshot()['reason'], 'ACTION_EXPIRED')
        token = self.authority.claim('manual')
        self.authority.command(token, (0,0,0), .1)
        self.assertIsNone(self.authority.snapshot()['owner'])
        self.authority.stop('OPERATOR_STOP', revoke=True)
        self.assertIsNone(self.authority.snapshot()['scope'])


class ReceiverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.board = {}
        script = xyz_source()
        compile(script, '<RAM>', 'exec')
        exec(compile(script.rsplit('\nrun_wifi_usb(', 1)[0], '<RAM definitions>', 'exec'), cls.board)

    def test_exact_receiver_and_pc_loopback_all_axes(self):
        clock = Clock()
        link = Loopback(clock)
        receiver = self.board['Receiver'](link.drive, lambda a,b: a-b)
        link.receiver = receiver
        clock.receivers = [receiver]
        with XYZCar('mock', transport=link) as vehicle:
            vehicle.enable_xyz()
            for sx, sy, sz in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1),(1,-1,1)):
                expected = (-1.0*sy, 2.0*sx, -6.8755*sz)
                vehicle.drive_xyz((.02*sx,.01*sy,.12*sz), (1,-1,-1), 200)
                self.assertEqual(link.drive.history[-1], expected)
            self.assertEqual(vehicle.wheel_speeds(), (2,)*4)
            vehicle.stop()
            self.assertEqual(link.drive.history[-1], ('stop',))
            vehicle.drive(.5, 0)
            self.assertEqual(link.drive.history[-1], (0,.5,0))

    def test_watchdog_and_malformed_commands_stop(self):
        drive = Drive()
        receiver = self.board['Receiver'](drive, lambda a,b: a-b)
        call = lambda text, clock: receiver.handle(text.encode(), clock)
        call(f'HELLO {TOKEN}', 0)
        self.assertTrue(call(f'DRIVE_XY {TOKEN} 1 4 3 2 100', 0).startswith(b'OK'))
        call(f'STATUS {TOKEN} 2', 90)
        receiver.tick(100)
        self.assertEqual(drive.history[-1], ('stop',))
        call(f'HELLO {TOKEN}', 120)
        self.assertTrue(call(f'DRIVE_XY {TOKEN} 1 nan 3 2 100', 121).startswith(b'ERR'))
        self.assertEqual(drive.history[-1], ('stop',))
        self.assertIsNone(receiver.session)

    def test_slow_video_and_safety_disconnect(self):
        drive = Drive()
        receiver = self.board['Receiver'](drive, lambda a,b: a-b)
        receiver.handle(f'HELLO {TOKEN}'.encode(), 0)
        receiver.handle(f'DRIVE_XY {TOKEN} 1 1 0 0 200'.encode(), 0)
        class ClockMs:
            value = 30
            def ticks_ms(self): return self.value
            def ticks_diff(self, a, b): return a-b
        class Control:
            def poll(self): pass
            def close(self): receiver.disconnect()
        control = Control()
        control.receiver = receiver
        clock = ClockMs()
        self.assertIsNone(self.board['video_step'](control, clock, lambda: 'frame'))
        clock.value = 0
        def slow():
            clock.value = 176
            return 'frame'
        with self.assertRaises(RuntimeError):
            self.board['video_step'](control, clock, slow)
        self.assertEqual(drive.history[-1], ('stop',))


class VisionAndRecordTest(unittest.TestCase):
    def test_reference_and_candidate_can_be_compared(self):
        assets = BASELINE/'assets'/'fixtures'/'map_views'
        with tempfile.TemporaryDirectory() as tmp:
            result = review(assets, Path(tmp)/'compare')
            self.assertEqual(result['analyzed'], 9)
            self.assertEqual(result['v10_regular'], 3)
            self.assertEqual(result['v10_real'], 7)
            self.assertEqual(result['parking_candidates'], 2)
        rgb = (assets/'left_offset.png').read_bytes()
        _, result, stages = Reader().analyze(rgb,'HM',stage_images=True)
        self.assertTrue(stages['road_mask'].startswith(b'\x89PNG'))
        self.assertEqual(plan(result,20)['state'],'WAIT_CALIBRATION')
        self.assertEqual(plan(result,120)['state'],'STALE_FRAME')

    def test_replay_orientation_and_stages_preserve_original_bytes(self):
        from PIL import Image

        fixture = BASELINE/'assets'/'fixtures'/'map_views'/'left_offset.png'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root/'archive'
            archive.mkdir()
            native = archive/'upside_down.png'
            with Image.open(fixture) as image:
                image.transpose(Image.Transpose.ROTATE_180).save(native)
            archive.joinpath('upright.png').write_bytes(fixture.read_bytes())
            save_json(archive/'metadata.json', {'source': {'pre_rotation_deg': 180}})
            archive.joinpath('frames.jsonl').write_bytes(
                json_data({'file': native.name, 'received_ns': 1}) +
                json_data({'file': 'upright.png', 'received_ns': 2, 'pre_rotation_deg': 0}))
            lab = Lab(root/'work')
            try:
                lab.connect(replay=archive)
                until(lambda: lab.get_frame(2))
                observations = lab.observe(count=2, stages=True)
                self.assertEqual([o['pre_rotation_deg'] for o in observations], [180, 0])
                self.assertEqual(Path(observations[0]['files']['raw']).read_bytes(), native.read_bytes())
                self.assertEqual(Path(observations[0]['files']['rectified']).read_bytes(),
                                 Path(observations[1]['files']['rectified']).read_bytes())
                for observation in observations:
                    self.assertEqual(observation['vision']['pre_rotation_deg'], observation['pre_rotation_deg'])
                    self.assertFalse(observation['navigation']['executable'])
            finally:
                lab.close()

    def test_atomic_observe_pause_record_playback_and_hash(self):
        import cv2

        assets = BASELINE/'assets'/'fixtures'/'map_views'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lab = Lab(root)
            try:
                lab.connect(replay=assets, loop=True, fps=15)
                with self.assertRaises(ValueError):
                    lab.usb_connect(site_confirmed=True)
                lab.start_recording({'name':'fixture'})
                until(lambda: lab.get_frame())
                observed = lab.observe(count=1, stages=True, crop=[0,0,32,32])[0]
                self.assertEqual(hashlib.sha256(Path(observed['files']['raw']).read_bytes()).hexdigest(), observed['sha256'])
                self.assertIn('overlay', observed['files'])
                self.assertTrue(Path(observed['files']['crop']).is_file())
                lab.pause_recording(True)
                sleep(.15)
                paused = lab.record.status()['frames']
                dispatch(lab, 'annotation', {'text':'during pause'})
                sleep(.18)
                self.assertEqual(lab.record.status()['frames'], paused)
                lab.pause_recording(False)
                until(lambda: lab.record.status()['frames'] >= paused+4)
                result = lab.stop_recording()
                path = Path(result['path'])
                frames = jsonl(path/'frames.jsonl')
                self.assertEqual(len({r['segment'] for r in frames}), 2)
                self.assertIn('during pause',[r.get('text') for r in jsonl(path/'events.jsonl')])
                for name in ('raw_video.mp4','vision_video.mp4'):
                    capture = cv2.VideoCapture(str(path/name))
                    try:
                        read, frame = capture.read()
                        self.assertTrue(read, name)
                        self.assertEqual(frame.shape,(240,320,3))
                    finally:
                        capture.release()
                self.assertTrue(export(path,root/'bundle.zip')['verified_files'])
                self.assertEqual(read_json(path/'metadata.json')['source']['kind'],'offline_replay')
            finally:
                lab.close()

    def test_single_hardware_owner_and_address_validation(self):
        with HardwareOwner():
            with self.assertRaises(RuntimeError):
                HardwareOwner().acquire()
        with HardwareOwner():
            pass
        self.assertEqual(stream_url('http://192.168.4.1/stream'), 'http://192.168.4.1/stream')
        for value in ('http://router.test/stream', 'ftp://192.168.4.1/stream', 'http://8.8.8.8/stream'):
            with self.assertRaises(ValueError):
                stream_url(value)

    def test_corrupt_wifi_bytes_preserved_and_replay_recovers(self):
        gate = Event()
        class BrokenStream(BytesIO):
            headers = Message()
            headers['Content-Type'] = 'multipart/x-mixed-replace; boundary=frame'
            def read(self, size):
                gate.wait(2)
                return super().read(size)
        part = b'--frame\r\nContent-Length: 6\r\n\r\nwrong!'
        with tempfile.TemporaryDirectory() as tmp:
            lab = Lab(tmp)
            try:
                with patch.object(wifi_camera, 'build_opener', return_value=SimpleNamespace(open=lambda *_, **__: BrokenStream(part))):
                    lab.connect(url='http://192.168.4.1/stream')
                    path = Path(lab.start_recording({'name':'mock_mjpeg'}))
                    gate.set()
                    until(lambda: lab.stream_error)
                self.assertEqual(lab.stop_recording()['metrics']['video_faults'], 1)
                files = list((path/'raw_frames').glob('wifi_rejected_*.bin'))
                self.assertEqual([each.read_bytes() for each in files], [b'wrong!'])
                self.assertIsNone(lab.motion.snapshot()['scope'])
                lab.connect(replay=BASELINE/'assets'/'fixtures'/'map_views', loop=False)
                until(lambda: lab.get_frame())
                self.assertIsNone(lab.stream_error)
                self.assertIsNone(lab.motion.snapshot()['owner'])
            finally:
                gate.set()
                lab.close()

    def test_mjpeg_length_correction_checks_the_complete_boundary(self):
        class Stream(BytesIO):
            headers = Message()
            headers['Content-Type'] = 'multipart/x-mixed-replace; boundary=frame'

        first, second = b'\xff\xd8first\xff\xd9', b'\xff\xd8second\xff\xd9'
        prefix = b'--frame\r\nContent-Length: '
        first_part = prefix + str(len(first)+6).encode() + b'\r\n\r\n' + first
        second_part = prefix + str(len(second)).encode() + b'\r\n\r\n' + second
        feed = first_part + b'\r\n' + second_part
        with patch.object(wifi_camera, 'build_opener', return_value=SimpleNamespace(open=lambda *_, **__: Stream(feed))):
            with wifi_camera.WifiCamera('http://192.168.4.1/stream') as camera:
                corrected = camera.read_frame()
                self.assertEqual(corrected.jpeg, first)
                self.assertEqual(corrected.overread_payload, first + b'\r\n--fr')
                self.assertEqual(camera.read_frame().jpeg, second)
        bad_feed = first_part + b'\r\n' + second_part.replace(b'--frame', b'--fraud', 1)
        with patch.object(wifi_camera, 'build_opener', return_value=SimpleNamespace(open=lambda *_, **__: Stream(bad_feed))):
            with wifi_camera.WifiCamera('http://192.168.4.1/stream') as camera:
                with self.assertRaisesRegex(ValueError, 'does not match'):
                    camera.read_frame()

    def test_live_capture_logs_when_mjpeg_headers_and_payload_are_read(self):
        start = Event()
        release = Event()
        part = Event()

        class Stream(BytesIO):
            headers = Message()
            headers['Content-Type'] = 'multipart/x-mixed-replace; boundary=frame'

            def readline(self, size):
                start.wait(2)
                return super().readline(size)

            def read(self, size):
                part.set()
                release.wait(2)
                return super().read(size)

        jpeg = (BASELINE/'assets'/'fixtures'/'map_views'/'left_offset.png').read_bytes()
        from cv2 import imdecode, imencode, IMREAD_COLOR
        from numpy import frombuffer, uint8

        _, encoded = imencode('.jpg', imdecode(frombuffer(jpeg, uint8), IMREAD_COLOR))
        frame = b'--frame\r\nContent-Length: %d\r\n\r\n' % encoded.nbytes + encoded.tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            lab = Lab(tmp)
            try:
                opener = SimpleNamespace(open=lambda *_, **__: Stream(frame))
                with patch.object(wifi_camera, 'build_opener', return_value=opener):
                    lab.connect(url='http://192.168.4.1/stream')
                    path = Path(lab.start_recording({'name':'mock_mjpeg_timing'}))
                    start.set()
                    self.assertTrue(part.wait(2))
                    release.set()
                    until(lambda: lab.get_frame(1, raw=True))
                lab.stop_recording()
                recorded, = jsonl(path/'frames.jsonl')
                self.assertLessEqual(recorded['host_mjpeg_read_started_ns'], recorded['host_mjpeg_payload_started_ns'])
                self.assertLessEqual(recorded['host_mjpeg_payload_started_ns'], recorded['received_ns'])
            finally:
                start.set()
                release.set()
                lab.close()


if __name__ == '__main__':
    unittest.main()
