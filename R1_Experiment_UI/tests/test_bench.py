"""Qualify the independent bench service with the XYZ1 in-memory receiver."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
from threading import Thread
import unittest

from test_motion_capture import offline_rig, until
from bench import run_bench_pulse


class BenchTest(unittest.TestCase):
    def test_six_directions_and_combination_without_any_image(self):
        with tempfile.TemporaryDirectory() as folder, offline_rig(Path(folder), bench=True) as (client, serial):
            self.assertIsNone(client.status()['frame'])
            for mode in ('manual', 'codex', 'navigation'):
                with self.assertRaises(ValueError):
                    client.call('claim', owner=mode)
            for x, y, yaw in ((.02,0,0),(-.02,0,0),(0,.012,0),(0,-.012,0),
                              (0,0,.08),(0,0,-.08),(.01,.008,.035)):
                result = run_bench_pulse(client, (x,y,yaw), .22)
                self.assertTrue(result['passed'], result)
                self.assertEqual(result['request_id'], result['stop_ack']['request_id'])
                self.assertIsNone(client.status()['motion']['pending'])
                until(lambda: client.status()['wheels']['wheel_cm_s_vendor'] == [0,0,0,0])
            self.assertEqual(serial.drive.history[-1], ('stop',))
            self.assertGreater(client.call('record-stop')['metrics']['usb_status_replies'], 7)

    def test_stop_revokes_bench_and_prevents_automatic_restart(self):
        with tempfile.TemporaryDirectory() as folder, offline_rig(Path(folder), bench=True) as (client, serial):
            reports = []
            pulse = Thread(target=lambda: reports.append(run_bench_pulse(client, (.02,0,0), .42)))
            pulse.start()
            until(lambda: any(event['event'] == 'drive_acknowledged' for event in client.events()))
            client.call('stop')
            pulse.join(2)
            self.assertFalse(pulse.is_alive())
            self.assertFalse(reports[0]['passed'])
            self.assertEqual(reports[0]['stop_ack']['reason'], 'OPERATOR_STOP')
            self.assertIsNone(client.status()['motion']['scope'])
            self.assertEqual(serial.drive.history[-1], ('stop',))
            with self.assertRaises(RuntimeError):
                run_bench_pulse(client, (.02,0,0), .22)

    def test_regular_service_cannot_claim_independent_bench(self):
        with tempfile.TemporaryDirectory() as folder, offline_rig(Path(folder)) as (client, serial):
            with self.assertRaises(RuntimeError):
                run_bench_pulse(client, (.02,0,0), .22)
            self.assertNotIn('motion', client.calls)
            self.assertEqual(serial.drive.history[-1], ('stop',))

    def test_operator_stop_requires_the_operator_ack(self):
        with tempfile.TemporaryDirectory() as folder, offline_rig(Path(folder), bench=True) as (client, serial):
            expired = run_bench_pulse(client, (.02, 0, 0), .22, expect_operator_stop=True)
            self.assertFalse(expired['passed'])
            self.assertEqual(expired['stop_ack']['reason'], 'ACTION_DEADLINE')

        with tempfile.TemporaryDirectory() as folder, offline_rig(Path(folder), bench=True) as (client, serial):
            with ThreadPoolExecutor(max_workers=1) as pool:
                pulse = pool.submit(run_bench_pulse, client, (.02, 0, 0), .42, expect_operator_stop=True)
                until(lambda: any(event['event'] == 'drive_acknowledged' for event in client.events()))
                client.call('stop')
                stopped = pulse.result(timeout=2)
            self.assertTrue(stopped['passed'], stopped)
            self.assertEqual(stopped['stop_ack']['reason'], 'OPERATOR_STOP')
            self.assertEqual(stopped['request_id'], stopped['stop_ack']['request_id'])
            self.assertIsNone(client.status()['motion']['scope'])
            self.assertEqual(serial.drive.history[-1], ('stop',))

    def test_browser_trial_is_bench_only_and_one_shot(self):
        scope = dict(phase='bench_operator_stop', max_si=[.02, .02, .15], axis_signs=[1, 1, 1],
                     scope_seconds=6, max_action_seconds=.75, evidence='offline fixture only', area='fixture',
                     monitor_present=True, physical_stop_verified=True, clearance_verified=True,
                     explicit_approval=True, direction_mapping_reviewed=True, wheels_off_ground=True)
        with tempfile.TemporaryDirectory() as folder, offline_rig(Path(folder), bench=True) as (client, serial):
            with self.assertRaises(ValueError):
                client.call('bench-stop-trial')
            client.call('authorize-motion', **scope)
            until(lambda: client.status()['wheels'] is not None)
            trial = client.call('bench-stop-trial')['request_id']
            until(lambda: any(e['event'] == 'drive_acknowledged' and e.get('request_id') == trial for e in client.events()))
            with self.assertRaises(ValueError):
                client.call('bench-stop-trial')
            client.call('stop')
            until(lambda: any(e['event'] == 'stop_acknowledged' and e.get('request_id') == trial
                              and e['reason'] == 'OPERATOR_STOP' for e in client.events()))
            self.assertIsNone(client.status()['motion']['scope'])
            with self.assertRaises(ValueError):
                client.call('bench-stop-trial')

        with tempfile.TemporaryDirectory() as folder, offline_rig(Path(folder)) as (client, serial):
            with self.assertRaises(ValueError):
                client.call('authorize-motion', **scope)
            with self.assertRaises(ValueError):
                client.call('bench-stop-trial')

    def test_serial_fault_revokes_scope_and_stops_receiver(self):
        with tempfile.TemporaryDirectory() as folder, offline_rig(Path(folder), bench=True) as (client, serial):
            with ThreadPoolExecutor(max_workers=1) as pool:
                pulse = pool.submit(run_bench_pulse, client, (.02,0,0), .42)
                until(lambda: any(event['event'] == 'drive_acknowledged' for event in client.events()))
                serial.drop_replies = True
                with self.assertRaisesRegex(RuntimeError, '串口故障'):
                    pulse.result(timeout=3)
            self.assertEqual(client.status()['usb']['phase'], 'fault')
            self.assertIsNone(client.status()['motion']['scope'])
            self.assertIsNone(client.status()['motion']['pending'])
            self.assertEqual(serial.drive.history[-1], ('stop',))
