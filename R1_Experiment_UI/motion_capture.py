"""Run a bounded, already authorized action and retain same-stream scene evidence."""

from math import isfinite
from time import monotonic, sleep
from uuid import uuid4

from motion import vector


END_REASONS = {'ACTION_EXPIRED', 'ACTION_DEADLINE'}


class MotionCapture:
    def __init__(self, client):
        self.client = client
        status = client.status()
        self.context = self._context(status)
        self.path = status['recording']['path']
        self.generation = status['motion']['generation']

    @staticmethod
    def _context(status):
        source = status.get('source') or {}
        motion, usb, record = (status[key] for key in ('motion', 'usb', 'recording'))
        frame, scope = status.get('frame'), motion.get('scope')
        if (source.get('kind') != 'car_wifi' or not status.get('connected') or not frame
                or usb['phase'] != 'connected' or not usb['xyz']
                or not scope or 'codex' not in scope['modes']
                or record['state'] != 'recording' or not record['path'] or record['error'] or record['overflow']):
            raise RuntimeError('采景动作需要正常图传、XYZ1、进行中的录制及本次 Codex 运动授权')
        return status['session'], frame['stream'], record['path'], scope['deadline']

    def _status(self):
        status = self.client.status()
        if self._context(status) != self.context:
            raise RuntimeError('采景期间会话、图传、录制或授权已经改变')
        return status

    @staticmethod
    def _frame_ready(status):
        if status.get('ground_check_mode'):
            return status['frame_age_ms'] is not None and status['frame_age_ms'] <= 250
        return status['frame_fresh']

    def _photograph(self, deadline, generation, *, after_ns=0):
        while monotonic() < deadline:
            status = self._status()
            motion = status['motion']
            if motion['generation'] != generation or motion['owner']:
                raise RuntimeError('采景期间控制权或停止代数已改变')
            frame = status['frame']
            if self._frame_ready(status) and frame['received_ns'] > after_ns:
                for observation in self.client.call('observe', count=1):
                    if (observation['session'] == self.context[0] and observation['stream'] == self.context[1]
                            and observation['received_ns'] >= frame['received_ns']
                            and observation['files'].get('raw') and observation['files'].get('overlay')):
                        check = self._status()['motion']
                        if check['generation'] != generation or check['owner']:
                            raise RuntimeError('保存采景帧时控制权或停止状态已改变')
                        return observation
            sleep(.025)
        raise RuntimeError('等待同一图传的新鲜采景帧超时')

    def _completion(self, request_id, deadline, receipt):
        while monotonic() < deadline:
            status = self._status()
            motion = status['motion']
            if motion['owner'] not in (None, 'codex') or motion['generation'] > self.generation + 1:
                raise RuntimeError('运动期间控制权被接管或安全状态改变')
            for event in self.client.events():
                if event.get('kind') != 'control' or event.get('request_id') != request_id:
                    continue
                if event['event'] == 'drive_acknowledged' and event['generation'] == self.generation:
                    receipt.setdefault('drive_ack', event)
                elif event['event'] == 'stop_requested' and event['reason'] not in END_REASONS:
                    raise RuntimeError(f"运动提前中止 {event['reason']}")
                elif event['event'] == 'stop_acknowledged' and event['generation'] == self.generation + 1:
                    if event['reason'] not in END_REASONS or 'drive_ack' not in receipt:
                        raise RuntimeError('没有取得成对的动作回执与正常停车回执')
                    receipt['stop_ack'] = event
                    return
            sleep(.025)
        raise RuntimeError('等待动作或停车回执超时')

    def run(self, speeds, duration, deadline, receipt):
        speeds = vector(speeds)
        if not any(speeds) or type(duration) not in (int, float) or not isfinite(duration) or duration < .05:
            raise ValueError('采景需要非零三轴速度和至少 0.05 秒的动作上限')
        initial = self._status()
        if duration > initial['motion']['scope']['maximum_action_s'] or monotonic() + duration > deadline:
            raise ValueError('采景动作超出当前的时长授权或实验时间预算')
        receipt['before'] = self._photograph(min(deadline, monotonic() + .8), self.generation)
        token = self.client.call('claim', owner='codex')['control_token']
        try:
            current = self._status()
            if not self._frame_ready(current) or current['motion']['generation'] != self.generation:
                raise RuntimeError('动作提交前图像过期或停止状态已改变')
            if monotonic() + duration > deadline:
                raise RuntimeError('剩余实验时间不足以提交动作')
            request_id = receipt['request_id'] = uuid4().hex
            command = self.client.call('motion', token=token, speeds=speeds, duration=duration, request_id=request_id)
            if command['request_id'] != request_id:
                raise RuntimeError('程序收到的动作编号与本次提交不一致')
            self._completion(request_id, min(deadline, monotonic() + duration + .65), receipt)
            stop = receipt['stop_ack']
            self.generation = stop['generation']
            receipt['after'] = self._photograph(min(deadline, monotonic() + .8), self.generation,
                                                 after_ns=stop['host_monotonic_ns'])
        finally:
            if 'stop_ack' not in receipt:
                try:
                    self.client.call('release', token=token)
                except (RuntimeError, OSError, ValueError) as error:
                    receipt['release_error'] = str(error)
