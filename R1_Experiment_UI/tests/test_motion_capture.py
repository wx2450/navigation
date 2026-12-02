"""Exercise the deployed recipe, recorder and receiver with in-memory hardware."""

from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import tempfile
from time import monotonic, monotonic_ns
import unittest
from unittest.mock import patch

from test_lab import BASELINE, Lab, Loopback, XYZCar, dispatch, json_data, jsonl, until, xyz_source
from main import run_recipe


class LoopbackClock:
    def __init__(self):
        self.origin = monotonic()
        self.receivers = []

    def millis(self):
        return int(1000 * (monotonic() - self.origin))

    def sleep(self, _):
        for receiver in self.receivers:
            receiver.tick(self.millis())


class LocalClient:
    def __init__(self, lab):
        self.lab = lab
        self.calls = []
        self.hide_drive_ack = False
        self.takeover_on_ack = False

    def status(self):
        return json.loads(json_data(self.lab.status()))

    def events(self):
        events = self.lab.recent_events()
        if self.takeover_on_ack and any(row.get('event') == 'drive_acknowledged' for row in events):
            self.takeover_on_ack = False
            self.call('claim', owner='manual')
            events = self.lab.recent_events()
        return [row for row in events if not self.hide_drive_ack or row.get('event') != 'drive_acknowledged']

    def call(self, operation, **args):
        self.calls.append(operation)
        return json.loads(json_data(dispatch(self.lab, operation, args)))


@contextmanager
def offline_rig(root, *, bench=False, ground_check=False, with_video=True, ground_manual=False, road_vision=None,
                road_pause_margin=False, road_config=None, road_action_seconds=.45):
    board = {}
    exec(compile(xyz_source().rsplit('\nrun_wifi_usb(', 1)[0], '<offline receiver>', 'exec'), board)
    clock = LoopbackClock()
    transport = Loopback(clock)
    transport.receiver = board['Receiver'](transport.drive, lambda a, b: a-b)
    clock.receivers = [transport.receiver]
    lab = Lab(root, car_rotation_deg=0, bench_mode=bench, ground_check_mode=ground_check,
              road_follow_mode=road_vision is not None, road_config=road_config)
    client = LocalClient(lab)
    raw = (BASELINE/'assets'/'fixtures'/'map_views'/'left_offset.png').read_bytes()

    def feed(stop, tag, _):
        sequence = 0
        while not stop.wait(.038):
            sequence += 1
            lab._frame(tag, raw, 'png', monotonic_ns(), sequence, None)

    vision_patch = patch.object(lab.reader, 'analyze', side_effect=road_vision) if road_vision else nullcontext()
    with (patch.object(lab.hardware, 'acquire'), patch.object(lab, '_wifi', feed), vision_patch,
          patch.object(lab, 'devices', return_value=[{'com': 'mock'}]),
          patch('lab_service.XYZCar', side_effect=lambda port, **options: XYZCar(port, transport=transport, **options))):
        try:
            if not bench and with_video:
                lab.connect(url='http://192.168.4.1/stream')
                lab.source['test_fixture'] = 'in_memory_camera_and_serial'
                until(lambda: lab.status()['frame_fresh'])
            client.call('usb-connect', site_confirmed=True, xyz=True)
            until(lambda: lab.usb_state['phase'] == 'connected')
            lab.start_recording({'name': 'offline_motion_capture', 'data_origin': 'software_loopback',
                                 'notes': 'fixture and in-memory receiver only'})
            phase = ('road_follow' if road_vision else 'ground_check_manual' if ground_manual else
                     'ground_check' if ground_check else 'bench')
            lab.grant({'phase': phase,
                       'max_si': [.03, 0 if road_vision else .02, .15 if road_vision else .1], 'axis_signs': [1, -1, -1],
                       'scope_seconds': 15, 'max_action_seconds': road_action_seconds, 'evidence': 'offline fixture only',
                       'area': 'in-memory loopback', 'monitor_present': True, 'physical_stop_verified': True,
                       'clearance_verified': True, 'explicit_approval': True, 'direction_mapping_reviewed': True,
                       'wheels_off_ground': bench, 'bench_operator_stop_verified': ground_check,
                       'stopping_evidence': 'simulated fixture only', 'visual_pause_margin':road_pause_margin,
                       'route': vars(road_config.route) if road_config and road_config.route else None,
                       'stop_at_turn_position':road_config.stop_at_turn_position if road_config else False,
                       'approach_upper_s':road_config.approach_timeout_s if road_config else 4.,
                       'turn_position_reviewed':True})
            yield client, transport
        finally:
            lab.close()


def sample_recipe():
    return {'metadata': {'name': 'loopback scene pairing'}, 'maximum_seconds': 5, 'requires_source': 'car_wifi',
            'steps': [{'action': 'motion', 'speeds': [.012, 0, 0], 'seconds': .34},
                      {'action': 'motion', 'speeds': [0, .009, -.035], 'seconds': .34}]}


class MotionCaptureTest(unittest.TestCase):
    def test_nonvisual_ground_check_stops_and_blocks_manual_extension(self):
        with tempfile.TemporaryDirectory() as directory, offline_rig(Path(directory), ground_check=True,
                                                                    with_video=False) as (client, transport):
            self.assertIsNone(client.status()['frame'])
            for denied_owner in ('manual', 'navigation'):
                with self.assertRaises(ValueError):
                    client.call('claim', owner=denied_owner)
            token = client.call('claim', owner='codex')['control_token']
            request = client.call('motion', token=token, speeds=(.02, 0, 0), duration=.24)['request_id']
            until(lambda: any(row['event'] == 'drive_acknowledged' and row.get('request_id') == request
                              for row in client.events()))
            until(lambda: any(row['event'] == 'stop_acknowledged' and row.get('request_id') == request
                              for row in client.events()))
            self.assertEqual(transport.drive.history[-1], ('stop',))

    def test_ground_manual_key_releases_or_expires_only_one_motion(self):
        for release in (True, False):
            with tempfile.TemporaryDirectory() as directory, offline_rig(Path(directory), ground_check=True,
                                                                        with_video=False, ground_manual=True) as (client, transport):
                owner = 'manual'
                token = client.call('claim', owner=owner)['control_token']
                request = client.call('motion', token=token, speeds=(.02, 0, 0), duration=.38)['request_id']
                with self.assertRaises(ValueError):
                    client.call('motion', token=token, speeds=(.02, 0, 0), duration=.24)
                until(lambda: any(row['event'] == 'drive_acknowledged' and row.get('request_id') == request
                                  for row in client.events()))
                if release:
                    client.call('release', token=token)
                until(lambda: any(row['event'] == 'stop_acknowledged' and row.get('request_id') == request
                                  for row in client.events()))
                with self.assertRaises(ValueError):
                    client.call('claim', owner=owner)
                self.assertIsNone(client.status()['motion']['scope'])
                self.assertEqual(transport.drive.history[-1], ('stop',))

    def test_recipe_preserves_recording_and_pairs_two_actions(self):
        with tempfile.TemporaryDirectory() as directory, offline_rig(Path(directory)) as (client, transport):
            result = run_recipe(client, sample_recipe())
            self.assertTrue(result['passed'], result.get('error'))
            self.assertEqual(client.status()['recording']['state'], 'recording')
            self.assertNotIn('record-start', client.calls)
            self.assertEqual(len(result['steps']), 2)
            for step in result['steps']:
                self.assertEqual(step['request_id'], step['drive_ack']['request_id'])
                self.assertEqual(step['request_id'], step['stop_ack']['request_id'])
                self.assertLess(step['before']['received_ns'], step['after']['received_ns'])
                self.assertGreater(step['after']['received_ns'], step['stop_ack']['host_monotonic_ns'])
            self.assertIn((0, 1.2, 0), transport.drive.history)
            self.assertIn((-.9, 0, 2.0054), transport.drive.history)
            ended = client.call('record-stop')
            path = Path(ended['path'])
            self.assertTrue(Path(result['trace']).is_file())
            self.assertGreater(len(jsonl(path/'wheel_feedback.jsonl')), 0)
            self.assertGreater(ended['metrics']['stored_frames'], 0)

    def test_missing_ack_does_not_pass_or_execute_next_action(self):
        with tempfile.TemporaryDirectory() as directory, offline_rig(Path(directory)) as (client, _):
            client.hide_drive_ack = True
            result = run_recipe(client, sample_recipe())
            self.assertFalse(result['passed'])
            self.assertEqual(client.calls.count('motion'), 1)
            self.assertNotIn('after', result['steps'][0])
            self.assertEqual(client.status()['recording']['state'], 'recording')

    def test_manual_takeover_aborts_recipe_without_ending_recording(self):
        with tempfile.TemporaryDirectory() as directory, offline_rig(Path(directory)) as (client, _):
            client.takeover_on_ack = True
            result = run_recipe(client, sample_recipe())
            self.assertFalse(result['passed'])
            self.assertEqual(client.calls.count('motion'), 1)
            self.assertEqual(client.status()['motion']['owner'], 'manual')
            self.assertEqual(client.status()['recording']['state'], 'recording')


if __name__ == '__main__':
    unittest.main()
