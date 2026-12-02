"""Issue a single explicitly authorized bench pulse without using camera data."""

from math import isfinite
from time import monotonic, sleep
from uuid import uuid4

from motion import vector


def run_bench_pulse(client, speeds, seconds, *, expect_operator_stop=False, on_drive_ack=None):
    speeds = vector(speeds)
    if not any(speeds) or type(seconds) not in (int, float) or not isfinite(seconds) or not .05 <= seconds <= .75:
        raise ValueError('需要非零三轴指令和 0.05 至 0.75 秒的动作上限')
    state = client.status()
    scope = state['motion']['scope']
    if (not state.get('bench_mode') or state['usb']['phase'] != 'connected' or not state['usb']['xyz'] or
            not scope or scope['phase'] != 'bench' or scope['modes'] != ['bench'] or
            not (state['wheels'] and state['wheels']['wheel_cm_s_vendor'] == [0, 0, 0, 0]) or
            state['host_monotonic_ns'] - state['wheels']['host_monotonic_ns'] > 250_000_000):
        raise RuntimeError('需要台架专用会话、运动授权、XYZ1 和近期四轮零速反馈')
    generation = state['motion']['generation']
    token = client.call('claim', owner='bench')['control_token']
    passed = False
    expected_reasons = ('OPERATOR_STOP',) if expect_operator_stop else ('ACTION_EXPIRED', 'ACTION_DEADLINE')
    result = {'evidence': 'protocol_only', 'request_id': uuid4().hex, 'speeds_si': speeds,
              'maximum_seconds': seconds, 'drive_ack': None, 'stop_ack': None}
    try:
        client.call('motion', token=token, speeds=speeds, duration=seconds, request_id=result['request_id'])
        deadline = monotonic() + seconds + .85
        while monotonic() < deadline:
            for event in client.events():
                if event.get('request_id') != result['request_id']:
                    continue
                if (event['event'] == 'drive_acknowledged' and event['generation'] == generation and
                        result['drive_ack'] is None):
                    result['drive_ack'] = event
                    if on_drive_ack is not None:
                        on_drive_ack()
                if event['event'] == 'stop_acknowledged' and event['generation'] == generation + 1:
                    result['stop_ack'] = event
                    passed = bool(result['drive_ack']) and event['reason'] in expected_reasons
                    return {**result, 'passed': passed}
            current = client.status()
            if current['session'] != state['session'] or current['usb']['phase'] != 'connected':
                raise RuntimeError('台架会话已改变或串口故障')
            sleep(.025)
        return {**result, 'passed': False, 'error': '等待台架动作或停车回执超时'}
    finally:
        if not passed:
            client.call('stop')
