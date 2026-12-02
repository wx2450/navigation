"""Host motion authority and extension of the supplied Car protocol."""
from dataclasses import dataclass
from math import degrees, isfinite, sqrt
from threading import Condition, Lock
from time import monotonic, monotonic_ns, sleep
from uuid import uuid4

from lab_common import now
from pc_car import Car

ZERO = (0.0, 0.0, 0.0)
BENCH_OPERATOR_PHASE = 'bench_operator_stop'
BENCH_OPERATOR_SPEEDS = (.02, 0., 0.)
BENCH_OPERATOR_DURATION = .75
GROUND_MANUAL_PHASE = 'ground_check_manual'
ROAD_FOLLOW_PHASE = 'road_follow'
USB_MANUAL_CAPTURE_PHASE = 'usb_manual_capture'
ROAD_FRESH_NS = 100_000_000
ROAD_MARGIN_NS = 75_000_000
LIVE_CAMERA_SOURCES = ('car_wifi', 'car_usb')
ONE_SHOT_PHASES = (BENCH_OPERATOR_PHASE, GROUND_MANUAL_PHASE, ROAD_FOLLOW_PHASE)
PRIORITY = {'navigation': 1, 'codex': 2, 'manual': 3, 'bench': 2, 'bench_operator': 2}


def frame_freshness_start(frame):
    received = frame['received_ns']
    # USB requests the board's snapshot after this host timestamp. Clocks are not synchronized.
    return min(received, frame.get('capture_requested_ns', received))


def is_turn_control_source(decision, frame):
    if decision.get('command_source') == 'bounded_link':
        return True
    if decision.get('command_source') != 'turn_visual' or not frame:
        return False
    proof = decision.get('turn_edge_guidance') or {}
    line = proof.get('line')
    return bool(proof.get('valid') is True and type(proof.get('frame_id')) is int and
                proof['frame_id'] == frame.get('frame_id') and proof.get('stream') == frame.get('stream') and
                proof.get('target_action') == decision.get('junction_action') and
                proof.get('target_action') in ('left', 'right') and
                isinstance(line, (tuple,list)) and len(line) == 2 and
                all(isinstance(p,(tuple,list)) and len(p) == 2 and
                    all(type(v) in (int,float) and isfinite(v) for v in p) for p in line))


def vector(values):
    if (not isinstance(values, (list, tuple)) or len(values) != 3 or
            not all(type(value) in (int, float) and isfinite(value) for value in values)):
        raise ValueError('需要三个有限的 SI 速度分量')
    return tuple(float(value) for value in values)


@dataclass(frozen=True)
class Scope:
    evidence: str
    phase: str
    deadline: float
    max_si: tuple
    signs: tuple
    maximum_action_s: float
    area: str
    modes: tuple
    visual_pause_margin: bool = False
    manual_turn_direction: str | None = None
    manual_hold_seconds: float | None = None
    manual_allow_reverse: bool = False
    turn_max_si: tuple | None = None


class XYZCar(Car):
    def __init__(self, port, *, transport=None, priority_stop=False):
        if transport is not None:
            super().__init__(port, transport=transport)
            return
        import serial

        # Windows may reset the established USB session if the port is reconfigured after HELLO.
        link = serial.Serial(None, baudrate=115200, timeout=.005 if priority_stop else .02,
                             write_timeout=.020 if priority_stop else .2,
                             xonxoff=False, rtscts=False, dsrdtr=False)
        link.port = port
        link.dtr = False
        try:
            link.open()
            sleep(.4)
            link.reset_input_buffer()
            link.dtr = True
            sleep(.25)
            super().__init__(port, transport=link)
        except BaseException:
            if link.is_open:
                link.close()
            raise

    def enable_xyz(self):
        self._sequence += 1
        key = '{} {}'.format(self._token, self._sequence)
        self._exchange('CAPS ' + key, 'XYZ1 ' + key)

    def video_timing(self, profile=None):
        self._sequence += 1
        key = '{} {}'.format(self._token, self._sequence)
        request = 'VIDSTAT '+key if profile is None else 'VIDMODE '+key+' '+profile.upper()
        fields = self._exchange(request, 'TIMING '+key, prefix=True).split()[3:]
        names = ('captured', 'sent', 'capture_deferrals', 'display_deferrals', 'capture_max_ms',
                 'display_max_ms', 'discarded_before_send', 'sent_gap_active_max_ms', 'sent_gap_idle_max_ms')
        return dict(zip(names, map(int, fields), strict=True))

    def drive_xyz(self, speeds, signs, ttl_ms, *, interrupt=None, written=None):
        x, y, yaw = vector(speeds)
        if any(type(sign) is not int or sign not in (-1, 1) for sign in signs):
            raise ValueError('方向映射无效')
        lr, fb, turn = (100*y*signs[1], 100*x*signs[0], degrees(yaw)*signs[2])
        self._number(lr, 'LR', -20, 20)
        self._number(fb, 'FB', -20, 20)
        self._number(turn, 'turn', -90, 90)
        if type(ttl_ms) is not int or not 40 <= ttl_ms <= 240:
            raise ValueError('租期无效')
        self._sequence += 1
        key = '{} {}'.format(self._token, self._sequence)
        self._exchange('DRIVE_XY {} {:.4f} {:.4f} {:.4f} {}'.format(key, lr, fb, turn, ttl_ms), 'OK ' + key,
                       interrupt=interrupt, written=written)
        return lr, fb, turn


class Authority:
    def __init__(self, emit, *, simulation=False, road_frame_max_ns=ROAD_FRESH_NS):
        self.emit = emit
        self.simulation = simulation
        self.road_frame_max_ns = road_frame_max_ns
        self.lock = Lock()
        self.road_signal = Condition(self.lock)
        self.road_wire = None
        self.road_inflight = None
        self.scope = None
        self.owner = None
        self.token = None
        self.pending = None
        self.manual_intent = None
        self.stop_generation = 0
        self.last_stop = 'BOOT_DISARMED'
        self.stopped_request_id = None

    def grant(self, scope):
        with self.lock:
            self._stop('NEW_SCOPE')
            self.scope = scope
            self.emit('events', {'event': 'scope_granted', 'evidence': scope.evidence, 'phase': scope.phase,
                                 'area': scope.area, 'scope_deadline_monotonic_s': scope.deadline})

    def _stop(self, reason, revoke=False, *, manual_image_wait=False):
        self.stopped_request_id = self.pending['request_id'] if self.pending else None
        state = {key: self.pending[key] for key in ('road_state', 'command_source', 'state_deadline_ns')
                 if self.pending and key in self.pending}
        revoke = revoke or bool(self.pending and self.scope and self.scope.phase in ONE_SHOT_PHASES)
        self.owner = self.token = self.pending = None
        self.manual_intent = None
        if revoke:
            self.scope = None
        self.stop_generation += 1
        self.last_stop = reason
        evidence = {}
        wire = self._road_limit()
        self.road_wire = self.road_inflight = None
        self.road_signal.notify_all()
        if wire:
            frame, received, deadline, _, freshness_start = wire
            evidence = {'visual_frame_id':frame, 'visual_received_ns':received, 'visual_stop_deadline_ns':deadline}
            if freshness_start != received:
                evidence['visual_freshness_start_ns'] = freshness_start
        self.emit('control', {'event': 'stop_requested', 'reason': reason, 'generation': self.stop_generation,
                              'request_id': self.stopped_request_id, **({'manual_image_wait':True} if manual_image_wait else {}),
                              **evidence, **state})

    def _pause_manual_for_image(self, token):
        intent = self.manual_intent
        if (not self.scope or self.scope.phase != USB_MANUAL_CAPTURE_PHASE or self.owner != 'manual' or
                token != self.token or not intent or intent.get('image_paused')):
            return False
        scope, owner, saved_token = self.scope, self.owner, self.token
        stamp = monotonic_ns()
        if stamp >= min(intent['key_deadline_ns'], intent['hold_deadline_ns'], round(scope.deadline*1e9)):
            self._stop('MANUAL_KEYS_EXPIRED', revoke=True)
            return False
        self._stop('VISION_NOT_FRESH', manual_image_wait=True)
        self.scope, self.owner, self.token = scope, owner, saved_token
        self.manual_intent = {**intent, 'image_paused':True, 'pause_ns':stamp, 'started_ns':stamp}
        self.road_signal.notify_all()
        return True

    def pause_manual_for_image(self, token):
        with self.road_signal:
            return self._pause_manual_for_image(token)

    def _road_limit(self):
        if self.road_wire and self.road_inflight:
            return min(self.road_wire, self.road_inflight, key=lambda frame: frame[2])
        return self.road_wire or self.road_inflight

    def _check_road_deadline(self, stamp):
        if self.manual_intent and (stamp >= self.manual_intent['key_deadline_ns'] or
                                   stamp >= self.manual_intent['hold_deadline_ns'] or
                                   monotonic() >= self.scope.deadline):
            reason = ('MANUAL_HOLD_EXPIRED' if stamp >= self.manual_intent['hold_deadline_ns'] else
                      'SCOPE_EXPIRED' if monotonic() >= self.scope.deadline else 'MANUAL_KEYS_EXPIRED')
            self._stop(reason, revoke=True)
            return
        limit = self._road_limit()
        if self.road_inflight and monotonic() >= self.pending['expires_monotonic_s']:
            self._stop('DRIVE_REPLY_DEADLINE', revoke=True)
            return
        if limit and stamp >= limit[2]:
            reason = limit[3] or ('VISION_NOT_FRESH' if stamp-limit[4] >= self.road_frame_max_ns else
                      'DRIVE_REPLY_DEADLINE' if self.road_inflight else 'VISUAL_MARGIN_STOP')
            if reason in ('VISION_NOT_FRESH', 'VISUAL_MARGIN_STOP') and self.scope and self.scope.phase == USB_MANUAL_CAPTURE_PHASE:
                self._pause_manual_for_image(self.token)
            else:
                self._stop(reason, revoke=True)

    def road_dispatch(self, pending):
        with self.road_signal:
            stamp = monotonic_ns()
            self._check_road_deadline(stamp)
            if self.pending is not pending:
                return False
            received = pending['visual_received_ns']
            freshness_start = pending.get('visual_freshness_start_ns', received)
            age_limit = min(ROAD_MARGIN_NS, self.road_frame_max_ns) if self.scope.visual_pause_margin else self.road_frame_max_ns
            deadline = freshness_start+age_limit
            if self.manual_intent:
                deadline = min(deadline, self.manual_intent['key_deadline_ns'], self.manual_intent['hold_deadline_ns'])
            state_deadline = pending.get('state_deadline_ns')
            state_limited = state_deadline is not None and state_deadline < deadline
            if state_limited:
                deadline = state_deadline
            if not received <= stamp < deadline:
                return False
            self.road_inflight = (pending['visual_frame_id'], received, deadline,
                                  'ROAD_STATE_DEADLINE' if state_limited else None, freshness_start)
            self.road_signal.notify_all()
            return True

    def road_written(self, generation):
        with self.road_signal:
            self._check_road_deadline(monotonic_ns())
            if self.stop_generation == generation:
                self.road_wire = self.road_inflight
                self.road_signal.notify_all()

    def road_acknowledged(self, generation):
        with self.road_signal:
            self._check_road_deadline(monotonic_ns())
            if self.stop_generation == generation:
                self.road_inflight = None
                self.road_signal.notify_all()

    def road_io_cancelled(self, generation):
        with self.lock:
            self._check_road_deadline(monotonic_ns())
            return self.stop_generation != generation

    def watch_road(self, closing):
        with self.road_signal:
            while not closing.is_set():
                stamp = monotonic_ns()
                self._check_road_deadline(stamp)
                limit = self._road_limit()
                deadlines = [limit[2]] if limit else []
                if self.manual_intent:
                    deadlines.extend((self.manual_intent['key_deadline_ns'], self.manual_intent['hold_deadline_ns'],
                                      round(self.scope.deadline*1e9)))
                delay = max(0., (min(deadlines)-stamp)/1e9) if deadlines else .1
                self.road_signal.wait(delay)

    def submit_manual_intent(self, token, speeds, duration, *, input_source='keyboard', keys=None):
        speeds = vector(speeds)
        with self.road_signal:
            stamp = monotonic_ns()
            self._check_road_deadline(stamp)
            scope = self.scope
            if (not scope or scope.phase != USB_MANUAL_CAPTURE_PHASE or self.owner != 'manual' or token != self.token or
                    monotonic() >= scope.deadline):
                raise ValueError('USB 人工采景需要当前人工授权和控制权')
            if (type(duration) not in (int, float) or not isfinite(duration) or
                    not .05 <= duration <= min(.22, scope.maximum_action_s) or input_source != 'keyboard'):
                raise ValueError('人工按键意图只接受 50–220 ms 死手期限')
            if ((speeds[0] < 0 and not scope.manual_allow_reverse) or speeds[1] != 0 or
                    (scope.manual_turn_direction == 'left' and speeds[2] < 0) or
                    (scope.manual_turn_direction == 'right' and speeds[2] > 0)):
                raise ValueError('人工采景禁止倒车、横移或未批准方向的转动')
            caps = scope.max_si
            if (any(value and not cap for value, cap in zip(speeds, caps)) or
                    sqrt(sum((value/cap)**2 for value, cap in zip(speeds, caps) if cap)) > 1.000001):
                raise ValueError('人工按键速度超出当前授权包络')
            if not any(speeds):
                self._stop('ZERO_OR_KEYS_RELEASED')
                return None
            previous = self.manual_intent
            self.manual_intent = {'intent_id': uuid4().hex, 'input_source': 'keyboard', 'keys': list(keys or ()),
                                  'speeds': speeds, 'started_ns': previous['started_ns'] if previous else stamp,
                                  'updated_ns': stamp, 'key_deadline_ns': stamp+round(duration*1e9),
                                  'image_paused': bool(previous and previous.get('image_paused')),
                                  'pause_ns': previous.get('pause_ns') if previous else None,
                                  'hold_deadline_ns': (previous['hold_deadline_ns'] if previous else
                                                       min(round(scope.deadline*1e9), stamp+round(scope.manual_hold_seconds*1e9)))}
            self.emit('control', {'event':'manual_intent_updated', **self.manual_intent,
                                 'manual_turn_direction':scope.manual_turn_direction})
            self.road_signal.notify_all()
            return self.manual_intent['intent_id']

    def stop(self, reason, *, revoke=False):
        with self.lock:
            self._stop(reason, revoke)

    def stop_if_pending(self, action, reason):
        with self.lock:
            if self.pending is action:
                self._stop(reason)

    def stop_if_owner(self, token, reason):
        with self.lock:
            if self.owner and token == self.token:
                self._stop(reason, revoke=True)

    def claim(self, owner, *, expected_scope=None):
        with self.lock:
            if (owner not in PRIORITY or not self.scope or owner not in self.scope.modes or
                    monotonic() >= self.scope.deadline or (expected_scope is not None and self.scope is not expected_scope)):
                raise ValueError('该模式没有当前运动授权')
            if self.owner and PRIORITY[owner] <= PRIORITY[self.owner]:
                raise ValueError('已经有活动控制者')
            if self.owner:
                self._stop('HIGHER_PRIORITY_TAKEOVER')
            self.owner, self.token = owner, uuid4().hex
            self.emit('control', {'event': 'owner_claimed', 'role': owner})
            return self.token

    def command(self, token, speeds, duration, *, request_id=None, visual_frame=None, road_decision=None):
        speeds = vector(speeds)
        with self.lock:
            t = monotonic()
            if not self.scope or not self.owner or token != self.token or t >= self.scope.deadline:
                raise ValueError('控制权或授权无效')
            if (type(duration) not in (int, float) or not isfinite(duration) or
                    not .05 <= duration <= self.scope.maximum_action_s):
                raise ValueError('动作时长超出获准范围')
            if self.owner == 'bench_operator' and (speeds != BENCH_OPERATOR_SPEEDS or duration != BENCH_OPERATOR_DURATION):
                raise ValueError('人工停车验收只接受规定的单次前向点动')
            following = self.scope.phase == ROAD_FOLLOW_PHASE
            manual_capture = self.scope.phase == USB_MANUAL_CAPTURE_PHASE
            turn_deadline = road_decision.get('state_deadline_ns') if road_decision else None
            turn_envelope = bool(following and self.owner == 'navigation' and self.scope.turn_max_si and
                                 road_decision and road_decision.get('state') == 'TURN' and
                                 is_turn_control_source(road_decision, visual_frame) and
                                 type(turn_deadline) is int and monotonic_ns() < turn_deadline)
            caps = self.scope.turn_max_si if turn_envelope else self.scope.max_si
            if turn_envelope:
                if any(abs(value) > cap+1e-9 for value, cap in zip(speeds, caps)):
                    raise ValueError('TURN速度超出本阶段授权包络')
            elif (any(value and not cap for value, cap in zip(speeds, caps)) or
                    sqrt(sum((value / cap)**2 for value, cap in zip(speeds, caps) if cap)) > 1.000001):
                raise ValueError('三轴合成速度超出授权包络')
            if manual_capture and (self.owner != 'manual' or not self.manual_intent or not visual_frame or
                    visual_frame['source'] != 'car_usb' or speeds != self.manual_intent['speeds'] or
                    not 0 <= monotonic_ns()-frame_freshness_start(visual_frame) <= self.road_frame_max_ns or
                    monotonic_ns() >= self.manual_intent['key_deadline_ns'] or
                    frame_freshness_start(visual_frame) <= self.manual_intent['started_ns'] or
                    (self.manual_intent.get('image_paused') and
                     self.manual_intent['updated_ns'] <= self.manual_intent['pause_ns'])):
                raise ValueError('USB 人工执行需要未过期按键意图和当前 USB 新图')
            if following and (self.owner != 'navigation' or not visual_frame or
                              visual_frame['source'] not in LIVE_CAMERA_SOURCES or speeds[0] <= 0 or speeds[1] != 0 or
                              not 0 <= monotonic_ns()-frame_freshness_start(visual_frame) <= self.road_frame_max_ns):
                raise ValueError('道路跟随需要近期实车新帧，且只允许前进和转向')
            road_fields = {}
            if (following or manual_capture) and 'capture_requested_ns' in visual_frame:
                road_fields['visual_freshness_start_ns'] = frame_freshness_start(visual_frame)
            if following and road_decision is not None:
                deadline = road_decision['state_deadline_ns']
                if deadline is not None and monotonic_ns() >= deadline:
                    raise ValueError('导航状态动作已经到期')
                road_fields.update(road_state=road_decision['state'], command_source=road_decision['command_source'],
                                   state_deadline_ns=deadline)
            if manual_capture:
                if self.manual_intent.get('image_paused'):
                    self.manual_intent['image_paused'] = False
                    self.emit('control', {'event':'manual_image_resumed', 'input_source':'keyboard',
                                         'visual_frame_id':visual_frame['frame_id'],
                                         'manual_intent_id':self.manual_intent['intent_id']})
                road_fields.update(road_state='MANUAL_CAPTURE', command_source='manual', input_source='keyboard',
                                   manual_intent_id=self.manual_intent['intent_id'], manual_keys=self.manual_intent['keys'],
                                   state_deadline_ns=self.manual_intent['hold_deadline_ns'])
            if not any(speeds):
                self._stop('ZERO_OR_KEYS_RELEASED')
                return None
            if (following or manual_capture) and self.pending:
                if (self.pending['visual_stream'] != visual_frame['stream'] or
                        visual_frame['frame_id'] <= self.pending['visual_frame_id'] or t >= self.pending['expires_monotonic_s']):
                    raise ValueError('道路跟随更新必须来自本次动作的更新实拍')
                self.pending = {**self.pending, 'speeds':speeds, 'visual_frame_id':visual_frame['frame_id'],
                                'visual_received_ns':visual_frame['received_ns'], **road_fields}
                self.emit('control', {'event': 'motion_updated', **self.pending})
                return self.pending['request_id']
            if self.pending and (self.owner != 'manual' or self.scope.phase == GROUND_MANUAL_PHASE):
                raise ValueError('已有进行中的有界动作')
            request_id = request_id or uuid4().hex
            self.pending = {'request_id': request_id, 'owner': self.owner, 'speeds': speeds,
                            'requested_monotonic_s': t, 'expires_monotonic_s': min(t+duration, self.scope.deadline),
                            'area': self.scope.area}
            if manual_capture:
                self.pending['expires_monotonic_s'] = self.manual_intent['hold_deadline_ns']/1e9
            if following or manual_capture:
                self.pending.update(visual_frame_id=visual_frame['frame_id'], visual_stream=visual_frame['stream'],
                                    visual_received_ns=visual_frame['received_ns'], **road_fields)
            self.emit('control', {'event': 'motion_requested', **self.pending})
            return request_id

    def release(self, token):
        with self.lock:
            if self.owner and token == self.token:
                self._stop('CONTROL_RELEASED')

    def snapshot(self, *, fault=None):
        with self.lock:
            if self.manual_intent:
                self._check_road_deadline(monotonic_ns())
            t = monotonic()
            if self.scope and t >= self.scope.deadline:
                self._stop('SCOPE_EXPIRED', revoke=True)
            elif self.pending and (fault or t >= self.pending['expires_monotonic_s']):
                self._stop(fault or 'ACTION_EXPIRED', revoke=bool(fault))
            return {'owner': self.owner, 'pending': self.pending, 'generation': self.stop_generation,
                    'reason': self.last_stop, 'stopped_request_id': self.stopped_request_id,
                    'scope': self.scope, 'manual_intent': self.manual_intent, 'stamp': now()}
