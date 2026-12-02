"""Single camera owner, vision pipeline, recorder and USB safety worker."""
from collections import deque
from copy import deepcopy
from contextlib import suppress
from dataclasses import asdict, replace
from hashlib import sha256
from math import hypot, pi, isfinite
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import monotonic, monotonic_ns, process_time
from urllib.parse import urlsplit
from uuid import uuid4
import ipaddress

from lab_common import BASELINE, ROOT, VERSION, atomic, digest, json_data, now, read_json, save_json
from hardware_owner import HardwareOwner
from host_metrics import distribution, memory_counters
from motion import (BENCH_OPERATOR_DURATION, BENCH_OPERATOR_PHASE, BENCH_OPERATOR_SPEEDS, GROUND_MANUAL_PHASE,
                    LIVE_CAMERA_SOURCES, ROAD_FOLLOW_PHASE, USB_MANUAL_CAPTURE_PHASE, Authority, Scope, XYZCar,
                    frame_freshness_start, is_turn_control_source, vector)
from pc_car import Car, CarConnectionError, DriveInterrupted
from recording import Recording, jsonl
from usb_inventory import car_ports
from usb_video import UsbVideoCar, UsbVideoError
from wifi_camera import WifiCamera
from V10_REAL.image_feedback import AXIS_SIGNS, diagnose as diagnose_ibvs, validate_model
from V10_REAL.planner import plan
from V10_REAL.road_follow import DEFAULT_ROAD_CONFIG, RoadFollower
from V10_REAL.vision import Reader


def stream_url(url):
    result = urlsplit(url)
    if (result.scheme != 'http' or result.username or result.password or result.query or result.fragment or
            not result.hostname or result.path not in ('', '/', '/stream')):
        raise ValueError('需要本次小车的 HTTP MJPEG 地址')
    address = ipaddress.IPv4Address(result.hostname)
    if not any(address in ipaddress.IPv4Network(network) for network in ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')):
        raise ValueError('图传地址须位于小车局域网')
    return url


def replay_inputs(folder, rotation_deg=None):
    folder = Path(folder).resolve(strict=True)
    recorded_rotation = replay_rotation(folder, rotation_deg)
    timeline = folder / 'frames.jsonl'
    if timeline.is_file():
        return [(folder / row['file'], row['received_ns'], row.get('segment'),
                 row.get('pre_rotation_deg', recorded_rotation) if rotation_deg is None else recorded_rotation)
                for row in jsonl(timeline) if row.get('file')]
    previous_r1 = folder / 'frames.json'
    if previous_r1.is_file() and (folder/'raw').is_dir():
        return [(folder/'raw'/row['file'], int(row['received_monotonic_s']*1e9), 'r1-original', recorded_rotation)
                for row in read_json(previous_r1)]
    return [(file, None, None, recorded_rotation) for file in sorted(folder.iterdir())
            if file.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp')]


def replay_rotation(folder, override=None):
    if override is not None:
        return override
    metadata = Path(folder) / 'metadata.json'
    source = read_json(metadata).get('source') if metadata.is_file() else None
    return (source or {}).get('pre_rotation_deg', 0)


class RoadStartNotReady(ValueError):
    def __init__(self, reasons, *, retryable=False):
        self.reasons = reasons
        self.retryable = retryable
        super().__init__('暂不能开始：'+'；'.join(reasons))


class Lab:
    def __init__(self, data, *, calibration=None, fallback=True, car_rotation_deg=None, bench_mode=False,
                 ground_check_mode=False, ibvs_model=None, road_follow_mode=False, video_timing=None, road_config=None,
                 usb_motion=False, usb_manual_capture=False, manual_permit=None):
        if manual_permit is not None and not usb_manual_capture:
            raise ValueError('预批准人工策略仅用于 USB 人工采景服务')
        if usb_manual_capture:
            if road_follow_mode or bench_mode or ground_check_mode or ibvs_model is not None or video_timing is not None:
                raise ValueError('USB 人工采景使用独立会话，不与自动道路或台架模式混用')
            road_follow_mode, usb_motion = True, True
        if bench_mode and ground_check_mode:
            raise ValueError('台架与地面低速核验模式不能同时启用')
        if ibvs_model is not None and (bench_mode or ground_check_mode or calibration):
            raise ValueError('图像反馈诊断使用独立的无运动会话及原生像素')
        if road_follow_mode and (bench_mode or ground_check_mode or ibvs_model is not None or calibration or not fallback):
            raise ValueError('道路跟随使用独立的原像素双边模式')
        if video_timing is not None and (not road_follow_mode or video_timing not in ('base', 'retry')):
            raise ValueError('图传调度诊断需要直道会话及已加载的诊断车端程序')
        if road_config is not None and not road_follow_mode:
            raise ValueError('道路参数配置与 --road-follow 配合使用')
        if usb_motion and (not road_follow_mode or video_timing is not None or
                           (road_config is not None and road_config.frame_max_ms > 300)):
            raise ValueError('USB 运动仅用于帧龄 300 ms 以内的独立道路跟随服务')
        self.ibvs_model = validate_model(ibvs_model) if ibvs_model is not None else None
        self.road_follow_mode = road_follow_mode
        self.usb_motion_mode = usb_motion
        self.usb_manual_capture_mode = usb_manual_capture
        self.manual_capture_permit = (dict(manual_permit) if isinstance(manual_permit, dict) else
                                      read_json(manual_permit) if manual_permit is not None else None)
        if self.manual_capture_permit is not None and not isinstance(self.manual_capture_permit, dict):
            raise ValueError('人工预批准策略必须是JSON对象')
        self.manual_capture_arm = None
        self.road_config = road_config or DEFAULT_ROAD_CONFIG
        self.road_follow_arm = None
        self.desktop_pause = None
        self.desktop_last_stop = None
        self.road_replay = None
        self.road_replay_key = None
        self.video_timing_profile = video_timing
        self.board_video_timing = None
        self.data = Path(data).resolve()
        self.bench_mode = bench_mode
        self.ground_check_mode = ground_check_mode
        self.data.mkdir(parents=True, exist_ok=True)
        self.id = uuid4().hex
        self.lock = Lock()
        self.operation = Lock()
        self.events_lock = Lock()
        self.vision_lock = Lock()
        self.capture_gate = Lock()
        self.record_ops = Lock()
        self.events = deque(maxlen=400)
        self.frames = deque(maxlen=100)
        self.raws = deque(maxlen=100)
        self.received = deque(maxlen=150)
        self.work = Queue(maxsize=1 if self.ibvs_model or road_follow_mode else 48)
        self.record = Recording(self.data/'experiments')
        self.hardware = HardwareOwner()
        self.reader = Reader(calibration, fallback=fallback, route_diagnostics=ground_check_mode,
                             road_config=self.road_config)
        if car_rotation_deg is None:
            car_rotation_deg = self.reader.calibration_rotation_deg
        self.car_rotation_deg = self.reader.check_rotation(180 if car_rotation_deg is None else car_rotation_deg)
        self.motion = Authority(self.emit, road_frame_max_ns=self.road_config.frame_max_ns)
        self.changes = Event()
        self.closing = Event()
        self.stream_stop = None
        self.usb_stop = None
        self.stream_task = None
        self.usb_task = None
        self.source = None
        self.connected = False
        self.stream_error = None
        self.usb_state = {'phase': 'disconnected', 'port': None, 'xyz': False}
        self.usb_video_stats = None
        self.wheels = None
        self.last_control = None
        self.last_record = None
        self.target = 'HM'
        self.parameters = {'stale_ms': self.road_config.frame_max_ms if road_follow_mode else 100}
        self.counts = {'received': 0, 'analyzed': 0, 'bad_frames': 0, 'vision_overflow': 0}
        if self.ibvs_model or road_follow_mode:
            self.counts['vision_replaced'] = 0
        self.stream_tag = None
        self.record_segment = 0
        self.boot_clock, self.boot_cpu = monotonic(), process_time()
        self.worker = Thread(target=self._vision, name='r1-vision', daemon=True)
        self.worker.start()
        if self.road_follow_mode:
            self.road_watch = Thread(target=self.motion.watch_road, args=(self.closing,),
                                     name='r1-road-stop-clock', daemon=True)
            self.road_watch.start()

    def emit(self, kind, item):
        row = {**now(), 'session': self.id, **item}
        if kind == 'control':
            self.last_control = row
            if item['event'] == 'stop_requested':
                reason = item.get('reason')
                arm = self.road_follow_arm
                if arm and arm.get('follower') is not None:
                    follower = arm['follower']
                    current = self.frames[-1] if self.frames else {}
                    detail = reason
                    if reason == 'ROAD_STATE_DEADLINE' and follower.state == 'APPROACH':
                        detail = ('APPROACH_VISUAL_PROGRESS_TIMEOUT' if type(follower.approach_total_deadline_ns) is int
                                  and type(follower.deadline_ns) is int and
                                  follower.deadline_ns < follower.approach_total_deadline_ns else 'APPROACH_TIMEOUT')
                    self.desktop_last_stop = {'state':follower.state, 'reason':reason, 'detail':detail,
                                              'trial_id':arm.get('id'), 'frame_id':(current.get('meta') or {}).get('frame_id'),
                                              'stopped_ns':row['host_monotonic_ns']}
                if (reason in ('DESKTOP_PAUSE', 'VISION_NOT_FRESH') and arm and self.connected
                        and self.usb_state.get('phase') == 'connected' and self.source
                        and self.source.get('kind') == 'car_usb' and self.received
                        and monotonic_ns()-self.received[-1] <= max(250_000_000, self.road_config.frame_max_ns)
                        and self.road_config.turn_position_mode == 'sign_exit'
                        and not arm['follower'].stop_reason):
                    # Store a reference only: STOP must not wait for vision_lock.
                    # Once arm is cleared, no future frame advances this follower.
                    self.desktop_pause = {'follower':arm['follower'], 'stream':arm['stream'],
                                          'route':self.road_config.route, 'paused_ns':monotonic_ns(),
                                          'reason':reason}
                elif reason not in ('DESKTOP_PAUSE', 'NEW_SCOPE', 'DESKTOP_START_WAIT'):
                    self.desktop_pause = None
                self.road_follow_arm = None
                if not item.get('manual_image_wait'):
                    self.manual_capture_arm = None
        with self.events_lock:
            self.events.append({'kind': kind, **row})
        self.record.offer(kind, row)
        if kind == 'control':
            self.changes.set()

    def devices(self):
        return car_ports()

    def set_target(self, target):
        if target not in ('HM', 'GS'):
            raise ValueError('导航目标必须为 HM 或 GS')
        self.target = target
        self.emit('events', {'event': 'target_changed', 'target': target})

    def connect(self, *, url=None, replay=None, usb_video=False, site_confirmed=False, motors_isolated=False,
                loop=False, fps=15, rotation_deg=None):
        if sum(bool(option) for option in (url, replay, usb_video)) != 1:
            raise ValueError('请选择 USB 图像、Wi-Fi 图传或回放路径')
        if type(fps) not in (int, float) or not 1 <= fps <= 60:
            raise ValueError('回放帧率需要在 1–60 FPS')
        if usb_video:
            if usb_video is not True or site_confirmed is not True or type(motors_isolated) is not bool:
                raise ValueError('USB 图像需要本次现场确认及明确的断能状态')
            if not self.usb_motion_mode and not motors_isolated:
                raise ValueError('USB 图像台架需要四电机物理断能')
            if self.bench_mode or self.ground_check_mode or self.video_timing_profile:
                raise ValueError('USB 图像需要普通或道路跟随服务，请退出专用底盘或 Wi-Fi 调度模式')
            port = self._car_port()
            source = {'kind':'car_usb', 'port':port, 'stationary':motors_isolated or not self.usb_motion_mode,
                      'motion_profile':self.usb_motion_mode,
                      'sensor_timestamp':'camera_ticks_ms_unsynchronized'}
            rotation = self.car_rotation_deg if rotation_deg is None else rotation_deg
        elif url:
            args = (stream_url(url),)
            source = {'kind': 'car_wifi', 'address': url, 'sensor_timestamp': 'UNKNOWN'}
            rotation = self.car_rotation_deg if rotation_deg is None else rotation_deg
            worker = self._wifi
        else:
            inputs = replay_inputs(replay, rotation_deg)
            if not inputs:
                raise ValueError('回放路径中没有图像')
            args = (inputs, loop, fps)
            source = {'kind': 'offline_replay', 'input': str(Path(replay).resolve()), 'sensor_timestamp': 'UNKNOWN'}
            orientations = {self.reader.check_rotation(item[3]) for item in inputs}
            rotation = next(iter(orientations)) if len(orientations) == 1 else None
            worker = self._replay
        source['pre_rotation_deg'] = self.reader.check_rotation(rotation) if url or usb_video else rotation
        with self.operation:
            self.motion.stop('SOURCE_CHANGED', revoke=True)
            self._disconnect_source()
            self._disconnect_usb()
            if url or usb_video:
                self.hardware.acquire()
            else:
                self.hardware.release()
            tag = uuid4().hex
            with self.lock:
                self.stream_tag = tag
                self.source = source
                self.connected = False
                self.stream_error = None
                self.received.clear()
                self.frames.clear()
                self.raws.clear()
            self.emit('events', {'event': 'source_open_requested', 'source': source, 'stream': tag})
            if usb_video:
                self._start_usb_session(port, True, video_tag=tag)
            else:
                stop = self.stream_stop = Event()
                thread = self.stream_task = Thread(target=self._receive, args=(worker, stop, tag, args), daemon=True,
                                                   name='r1-image-source')
                thread.start()
        return {'source': source, 'stream': tag}

    def _disconnect_source(self):
        if self.stream_stop:
            self.stream_stop.set()
            self.stream_task.join(4)
            if self.stream_task.is_alive():
                raise RuntimeError('旧图传仍未退出，暂不能切换数据源')
            self.stream_stop = self.stream_task = None
        self.connected = False

    def _disconnect_usb(self):
        if self.usb_stop:
            self.usb_stop.set()
            self.changes.set()
            self.usb_task.join(3)
            if self.usb_task.is_alive():
                raise RuntimeError('旧串口会话仍未退出')
            self.usb_stop = self.usb_task = None
        self.usb_state = {'phase': 'disconnected', 'port': None, 'xyz': False}
        self.wheels = None
        self.usb_video_stats = None

    def disconnect(self):
        self.motion.stop('DISCONNECT_REQUESTED', revoke=True)
        with self.operation:
            if self.motion.snapshot()['scope']:
                self.motion.stop('DISCONNECT_REQUESTED', revoke=True)
            self._disconnect_usb()
            self._disconnect_source()
            self.hardware.release()

    def _end_usb_video(self, tag, error=None, *, stop_reason=None):
        with self.lock:
            if tag != self.stream_tag:
                return
            if stop_reason:
                self.motion.stop(stop_reason, revoke=True)
            self.stream_tag = None
            self.connected = False
            self.stream_error = str(error) if error else None
            self.received.clear()
            self.frames.clear()
            self.raws.clear()
        if error:
            self.emit('events', {'event':'video_failed', 'source':'car_usb', 'stream':tag, 'error':str(error)})
        self.emit('events', {'event':'source_closed', 'source':'car_usb', 'stream':tag})

    def _receive(self, worker, stop, tag, args):
        try:
            worker(stop, tag, *args)
        except Exception as error:
            if not stop.is_set():
                self.stream_error = f'{type(error).__name__}: {error}'
                if not self.bench_mode:
                    self.motion.stop('VIDEO_FAULT', revoke=True)
                self.emit('events', {'event': 'video_failed', 'stream': tag, 'error': self.stream_error})
        finally:
            self.connected = False
            self.emit('events', {'event': 'source_closed', 'stream': tag})

    def _wifi(self, stop, tag, address):
        with WifiCamera(address, timeout=2) as camera:
            response = camera.response
            class TracedResponse:
                partial = None
                payload_started_ns = None

                def read(self, size):
                    if self.payload_started_ns is None:
                        self.payload_started_ns = monotonic_ns()
                    data = response.read(size)
                    self.partial = (self.partial or b'') + data
                    return data

                def __getattr__(self, name):
                    return getattr(response, name)

            camera.response = traced = TracedResponse()
            while not stop.is_set():
                traced.partial = None
                traced.payload_started_ns = None
                read_started_ns = monotonic_ns()
                try:
                    frame = camera.read_frame()
                except (OSError, EOFError, ValueError):
                    ticket = self.record.mark_frame()
                    if ticket and traced.partial is not None:
                        item = f'raw_frames/wifi_rejected_{uuid4().hex[:12]}.bin'
                        self.record.offer('events', {'event': 'malformed_jpeg_bytes_preserved', 'stream': tag,
                                                      'sha256': sha256(traced.partial).hexdigest()}, recording_id=ticket,
                                          content=(item, traced.partial))
                    raise
                if frame.overread_payload is not None and (ticket := self.record.mark_frame()):
                    payload = frame.overread_payload
                    item = f'raw_frames/wifi_boundary_{frame.frame_id:08}_{tag[:8]}.bin'
                    self.record.offer('events', {'event':'mjpeg_boundary_overread', 'stream':tag,
                                                  'stream_frame_id':frame.frame_id, 'sha256':sha256(payload).hexdigest(),
                                                  'declared_payload_bytes':len(payload), 'jpeg_bytes':len(frame.jpeg)},
                                      recording_id=ticket, content=(item, payload))
                self._frame(tag, frame.jpeg, 'jpg', int(frame.received_monotonic*1e9), frame.frame_id, None,
                            read_started_ns=read_started_ns, payload_started_ns=traced.payload_started_ns)

    def _replay(self, stop, tag, inputs, loop, fps):
        cycle = 0
        while not stop.is_set():
            previous = (None, None)
            for file, original_ns, segment, rotation in inputs:
                delay = (original_ns-previous[0])/1e9 if original_ns and previous[0] and segment == previous[1] else 1/fps
                if stop.wait(max(.001, min(delay, 2.0))):
                    return
                self._frame(tag, file.read_bytes(), file.suffix.lower().lstrip('.'), monotonic_ns(), None, original_ns,
                            original_file=file.name, original_segment=f'{cycle}:{segment}', rotation_deg=rotation)
                previous = (original_ns, segment)
            if not loop:
                return
            cycle += 1

    def _frame(self, stream, data, ext, received_ns, source_id, original_ns, *, original_file=None, rotation_deg=None,
               read_started_ns=None, payload_started_ns=None, original_segment=None, usb_frame=None):
        with self.lock:
            if stream != self.stream_tag:
                return
            self.connected = True
            self.counts['received'] += 1
            identity = self.counts['received']
            meta = {**now(), 'session': self.id, 'stream': stream, 'frame_id': identity, 'received_ns': received_ns,
                    'camera_exposure_ns': None, 'camera_frame_id': None, 'stream_receive_index': source_id,
                    'source': self.source['kind'], 'original_received_ns': original_ns, 'original_file': original_file,
                    'original_segment': original_segment,
                    'host_mjpeg_read_started_ns': read_started_ns,
                    'host_mjpeg_payload_started_ns': payload_started_ns,
                    'pre_rotation_deg': self.source['pre_rotation_deg'] if rotation_deg is None else rotation_deg,
                    'segment': f'{stream}-{self.record_segment}', 'size_bytes': len(data)}
            if usb_frame is not None:
                meta.update(camera_frame_id=usb_frame.camera_id, camera_ticks_ms=usb_frame.camera_ticks_ms,
                            capture_requested_ns=usb_frame.requested_ns)
            self.received.append(received_ns)
        entry = {'meta': meta, 'raw': data, 'ext': ext, 'target': self.target}
        meta['sha256'] = sha256(data).hexdigest()
        with self.capture_gate:
            ticket = self.record.mark_frame()
            if ticket and self.record.offer('frames', meta, recording_id=ticket,
                                            content=(f'raw_frames/{identity:08}.{ext}', data)):
                entry['ticket'] = ticket
            with self.lock:
                if stream == self.stream_tag:
                    self.raws.append(entry)
            try:
                self._queue_frame(entry)
            except Full:
                with self.lock:
                    self.counts['vision_overflow'] += 1
                self.emit('events', {'event': 'vision_queue_full', 'frame_id': identity})
        return identity

    def _queue_frame(self, entry):
        try:
            self.work.put_nowait(entry)
            return
        except Full:
            if not (self.ibvs_model or self.road_follow_mode):
                raise
        # The caller holds capture_gate, so a second producer cannot insert a barrier here.
        try:
            replaced = self.work.get_nowait()
        except Empty:
            self.work.put_nowait(entry)
            return
        self.work.task_done()
        if 'barrier' in replaced:
            self.work.put_nowait(replaced)
            raise Full
        self.work.put_nowait(entry)
        with self.lock:
            self.counts['vision_replaced'] += 1
        self.emit('events', {'event': 'vision_replaced_by_newer_frame', 'frame_id': replaced['meta']['frame_id'],
                             'replacement_frame_id': entry['meta']['frame_id']})

    def _vision(self):
        while not self.closing.is_set() or not self.work.empty():
            try:
                entry = self.work.get(timeout=.1)
            except Empty:
                continue
            if 'barrier' in entry:
                entry['barrier'].set()
                self.work.task_done()
                continue
            meta, ticket = entry['meta'], entry.get('ticket')
            early_result = None
            def publish_control(observation):
                nonlocal early_result
                if meta['stream'] != self.stream_tag:
                    return
                stamp = monotonic_ns()
                decision = self._road_decision(meta, observation, stamp)
                early_result = {**entry, 'vision':observation, 'overlay':None, 'navigation':None,
                                'road_follow':decision}
                with self.lock:
                    if meta['stream'] == self.stream_tag:
                        self.frames.append(early_result)
                self.changes.set()
            try:
                with self.vision_lock:
                    opts = {'road_follow': True, 'control_callback':publish_control} if self.road_follow_mode else {'image_feedback': True} if self.ibvs_model else {}
                    overlay, vision, _ = self.reader.analyze(entry['raw'], entry['target'],
                                                             rotation_deg=meta['pre_rotation_deg'], **opts)
            except Exception as error:
                overlay = None
                vision = {'error': f'{type(error).__name__}: {error}', 'target': entry['target']}
                with self.lock:
                    self.counts['bad_frames'] += 1
                self.emit('events', {'event': 'vision_failed', 'frame_id': meta['frame_id'], 'error': vision['error']})
                if meta['source'] == 'car_usb':
                    self._end_usb_video(meta['stream'], vision['error'], stop_reason='USB_VIDEO_DECODE_FAULT')
            decision_ns = monotonic_ns()
            age = (decision_ns-meta['received_ns'])/1e6
            navigation = plan(vision, age, stale_ms=self.parameters['stale_ms'])
            result = early_result if early_result is not None else dict(entry)
            result.update(vision=vision, overlay=overlay, navigation=navigation)
            if self.ibvs_model and meta['stream'] == self.stream_tag:
                result['image_feedback'] = diagnose_ibvs(meta, vision, self.ibvs_model, decision_ns)
            if self.road_follow_mode and meta['stream'] == self.stream_tag and (early_result is None or vision.get('error')):
                result['road_follow'] = self._road_decision(meta, vision, decision_ns)
            row = {'frame_id': meta['frame_id'], 'received_ns': meta['received_ns'], 'session': self.id,
                   'stream': meta['stream'], 'vision': vision}
            if ticket:
                name = f'overlays/{meta["frame_id"]:08}.png'
                self.record.offer('vision', row, recording_id=ticket, content=(name, overlay) if overlay else None)
                nav_row = {'frame_id': meta['frame_id'], 'received_ns': meta['received_ns'], 'navigation': navigation}
                if 'image_feedback' in result:
                    nav_row['image_feedback'] = result['image_feedback']
                if 'road_follow' in result:
                    nav_row['road_follow'] = result['road_follow']
                self.record.offer('navigation', nav_row, recording_id=ticket)
            with self.lock:
                if overlay:
                    self.counts['analyzed'] += 1
                if meta['stream'] == self.stream_tag and early_result is None:
                    self.frames.append(result)
            if self.road_follow_mode:
                self.changes.set()
            self.work.task_done()

    def _road_decision(self, meta, vision, stamp):
        arm = self.road_follow_arm
        if (arm and arm['stream'] == meta['stream'] and meta['source'] in LIVE_CAMERA_SOURCES and
                frame_freshness_start(meta) > arm['started_ns']):
            decision = arm['follower'].update(meta, vision, stamp)
            if not decision['command_source']:
                self.motion.stop_if_owner(arm['token'], decision['state'])
            return {**decision, 'evaluated_ns': stamp, 'trial_id': arm['id']}
        pause = self.desktop_pause
        if pause and pause['stream'] == meta['stream'] and pause['route'] == self.road_config.route:
            from V10_REAL.junction_visual import paused_scene_match
            follower = pause['follower']
            match = paused_scene_match(follower.previous_junction_visual, vision.get('junction_visual'), self.road_config)
            timer_valid = follower.deadline_ns is None or follower.deadline_ns > pause['paused_ns']
            if match.get('matched') and timer_valid:
                return {'state':'PAUSED', 'resume_state':follower.state, 'resume_available':True,
                        'pause_context_present':True, 'new_trial_available':False,
                        'pause_reason':pause['reason'], 'scene_match':match, 'proposal_si':(0.,0.,0.),
                        'command_source':None, 'state_deadline_ns':None, 'evaluated_ns':stamp,
                        'trial_id':None, 'frame_id':meta['frame_id']}
        if meta['source'] == 'offline_replay':
            key = (meta['stream'], meta['original_segment'])
            if key != self.road_replay_key:
                self.road_replay = RoadFollower(self.road_config)
                self.road_replay_key = key
            decision = self.road_replay.update(meta, vision, stamp)
        else:
            decision = RoadFollower(self.road_config).update(meta, vision, stamp)
        decision['start_road_valid'] = self._start_road_supported({'vision':vision})
        if pause and pause['stream'] == meta['stream'] and pause['route'] == self.road_config.route:
            decision.update(pause_context_present=True, resume_available=False,
                            resume_state=pause['follower'].state, pause_reason=pause['reason'], scene_match=match,
                            resume_reject_reason='PAUSE_SCENE_CHANGED' if timer_valid else 'PAUSED_STAGE_EXPIRED',
                            new_trial_available=bool(meta.get('source') in LIVE_CAMERA_SOURCES and
                                decision.get('state') == 'TRACK' and
                                self._start_road_supported({'vision':vision}, strong=True)))
        return {**decision, 'evaluated_ns': stamp, 'trial_id': None}

    def _start_road_supported(self, frame, *, strong=False):
        vision = frame.get('vision') or {}
        features = vision.get('ibvs_features') or {}
        lane = vision.get('image_plane') or {}
        if vision.get('error') or lane.get('source') == 'short_border_pair':
            return False
        exact = bool(features.get('reason') is None and
                     any(s.get('row') == self.road_config.target_row_px and
                         type(s.get('center')) in (int,float) and isfinite(s['center'])
                         for s in features.get('samples', ())))
        if exact and not strong:
            return True
        # The existing tracker can use a nearby supported pair row. Starting may
        # use that same evidence only with independently qualified full tape.
        if features.get('reason') not in ((None, 'ROWS_UNSUPPORTED') if strong else ('ROWS_UNSUPPORTED',)):
            return False
        evidence = vision.get('junction_visual') or {}
        pair = evidence.get('reacquire') or {}
        position = evidence.get('position') or {}
        outlets = evidence.get('exits') or {}
        samples = [sample for sample in features.get('samples', ())
                   if all(type(sample.get(key)) in (int,float) and isfinite(sample[key])
                          for key in ('row','left','right','center','width')) and
                   sample['left'] < sample['center'] < sample['right'] and sample['width'] >= 65]
        measured_target = bool(not strong and features.get('reason') == 'ROWS_UNSUPPORTED' and
                               len({sample['row'] for sample in samples}) >= 2 and
                               any(sample['row'] == self.road_config.target_row_px for sample in samples))
        arms = vision.get('inlet_arms') or {}
        connected = set(arms) | {side for side, outlet in outlets.items() if outlet.get('connected')}
        inlet_ok = pair.get('inlet_like') is False
        if measured_target and connected:
            if len(connected) != 1:
                return False
            side = next(iter(connected))
            corner = (arms.get(side) or outlets.get(side) or {}).get('corner')
            near_reference = position.get('near_corner_reference_row_px')
            if (not isinstance(corner, (list,tuple)) or len(corner) != 2 or
                    any(type(value) not in (int,float) or not isfinite(value) for value in corner) or
                    type(near_reference) not in (int,float) or not isfinite(near_reference) or
                    not 0 <= corner[0] <= 319 or not 0 <= corner[1] < near_reference):
                return False
            inlet_ok = True  # A measured target row and one distant corner still describe the inlet.
        if (not pair.get('dual_boundary') or not pair.get('continuity_ok') or not inlet_ok or
                position.get('candidate') or position.get('near_corners') or position.get('open_view_unlocalized') or
                any(outlet.get('candidate') for outlet in outlets.values()) or
                all((outlets.get(side) or {}).get('connected') for side in ('left','right'))):
            return False
        crossing = evidence.get('crossing') or {}
        threshold = self.road_config.junction_min_open_fraction
        if (crossing.get('pair_visible') is False and crossing.get('inlet_visible') is False and
                crossing.get('open_fraction', 0.) >= threshold and
                min(crossing.get('left_open_fraction', 0.), crossing.get('right_open_fraction', 0.)) >= threshold):
            return False
        transverse = vision.get('pixel_transverse') or {}
        if transverse.get('kind') == 'transverse_tape_candidate' and transverse.get('row_px') is not None:
            return False
        center, row, shared = lane.get('center_x_px'), lane.get('row'), lane.get('shared_rows')
        if (any(type(value) not in (int,float) or not isfinite(value) for value in (center,row,shared)) or
                not 0 <= center <= 319 or abs(row-self.road_config.target_row_px) > 12 or
                shared < self.road_config.junction_min_pair_rows):
            return False
        lines = [lane.get(side) for side in ('left','right')]
        if not all(isinstance(line, (list,tuple)) and len(line) == 2 and
                   all(isinstance(point, (list,tuple)) and len(point) == 2 and
                       all(type(value) in (int,float) and isfinite(value) for value in point) for point in line)
                   and line[0][1] <= row <= line[1][1] and line[1][1] > line[0][1] for line in lines):
            return False
        return True

    def get_frame(self, frame_id=None, *, raw=False):
        with self.lock:
            items = self.raws if raw else self.frames
            if frame_id is None and items:
                return items[-1]
            return next((item for item in reversed(items) if item['meta']['frame_id'] == frame_id), None)

    def observe(self, *, count=1, failures=False, stages=False, crop=None):
        if type(count) is not int or not 1 <= count <= 30:
            raise ValueError('连续观察帧数须为 1–30')
        with self.lock:
            pairs = [entry for entry in self.frames if not failures or entry['vision'].get('error') or entry['vision'].get('road_failure')]
            entries = pairs[-count:]
        if not entries:
            return []
        batch = self.data/'live'/self.id[:12]/uuid4().hex[:12]
        result = []
        for entry in entries:
            meta = entry['meta']
            child = batch/f'{meta["frame_id"]:08}'
            raw = child/f'raw.{entry["ext"]}'
            atomic(raw, entry['raw'])
            files = {'raw': str(raw)}
            if entry['overlay']:
                path = child/'overlay.png'
                atomic(path, entry['overlay'])
                files['overlay'] = str(path)
            if stages:
                with self.vision_lock:
                    _, _, images = self.reader.analyze(entry['raw'], entry['target'], stage_images=True,
                                                       rotation_deg=meta['pre_rotation_deg'])
                for name, image in images.items():
                    path = child/f'{name}.png'
                    atomic(path, image)
                    files[name] = str(path)
            if crop:
                from PIL import Image
                left, top, right, bottom = crop
                if not (0 <= left < right <= 320 and 0 <= top < bottom <= 240):
                    raise ValueError('裁剪区域超出图像')
                with Image.open(raw) as image:
                    patch = image.crop(crop).resize((2*(right-left), 2*(bottom-top)))
                    patch.save(child/'crop.png')
                files['crop'] = str(child/'crop.png')
            output = {**meta, 'vision': entry['vision'], 'navigation': entry['navigation'], 'files': files}
            if 'road_follow' in entry:
                output['road_follow'] = entry['road_follow']
            save_json(child/'observation.json', output)
            result.append(output)
        save_json(self.data/'live'/self.id[:12]/'latest_observation.json', result[-1])
        return result

    def usb_connect(self, *, site_confirmed=False, xyz=False):
        if site_confirmed is not True:
            raise ValueError('首次打开串口前需要本次现场安全确认')
        if self.usb_motion_mode:
            raise ValueError('USB 运动服务统一使用 USB 图控会话，Wi-Fi 仅供观察')
        if self.road_follow_mode and not xyz:
            raise ValueError('道路跟随需要 XYZ1')
        stationary_service = self.bench_mode or self.ground_check_mode
        if stationary_service and (not xyz or (self.source and self.source['kind'] != 'car_wifi')):
            raise ValueError('台架及地面核验仅接入 XYZ1 实车，回放时不可打开串口')
        if not stationary_service and (not self.source or self.source['kind'] != 'car_wifi'):
            raise ValueError('USB 工作限于实车图传会话')
        port = self._car_port()
        self.motion.stop('USB_NEW_SESSION', revoke=True)
        with self.operation:
            self._disconnect_usb()
            if stationary_service:
                self.hardware.acquire()
            self._start_usb_session(port, xyz)
        return self.usb_state

    def _car_port(self):
        devices = {entry['com'] for entry in self.devices()}
        if len(devices) != 1:
            raise ValueError(f'需要识别到唯一小车，当前数量 {len(devices)}')
        return devices.pop()

    def _start_usb_session(self, port, xyz, video_tag=None):
        self.wheels = None
        self.usb_state = {'phase':'connecting', 'port':port, 'xyz':False}
        stop = self.usb_stop = Event()
        thread = self.usb_task = Thread(target=self._usb, args=(port, stop, xyz, video_tag),
                                       name='r1-usb-owner', daemon=True)
        thread.start()

    def _open_stopped_usb(self, port, stop, xyz, video_tag=None, *, existing_car=None):
        for attempt in range(2 if self.road_follow_mode and existing_car is None else 1):
            car = None
            step = 'HELLO'
            try:
                if video_tag:
                    car = existing_car.renew_stopped_session(port) if existing_car is not None else UsbVideoCar(port)
                else:
                    car = XYZCar(port, priority_stop=self.road_follow_mode) if xyz else Car(port)
                step = 'STOP'
                stopped = self.motion.snapshot()
                sent = monotonic_ns()
                car.stop()
                ack = {'event':'stop_acknowledged', 'reason':stopped['reason'],
                       'generation':stopped['generation'], 'request_id':stopped['stopped_request_id'],
                       'wire_send_started_ns':sent}
                if xyz:
                    step = 'CAPS'
                    car.enable_xyz()
                if video_tag:
                    step = 'IMGMUX1'
                    car.enable_video()
                    if self.usb_motion_mode:
                        step = 'MOTCAP'
                        car.require_motion_profile(self.road_config.frame_max_ms)
                    self.usb_video_stats = car.stats
                if self.video_timing_profile:
                    step = 'VIDMODE'
                    self._board_timing(car, self.video_timing_profile)
                if self.road_follow_mode or video_tag:
                    step = 'STATUS'
                    self._wheel_feedback(car)
                return car, ack
            except BaseException as error:
                if car is not None:
                    with suppress(Exception):
                        car.close()
                if (existing_car is not None or attempt or not self.road_follow_mode or not isinstance(error, CarConnectionError) or
                        str(error) != 'Car rejected command: ERR protocol'):
                    raise
                # The scope was cleared before connecting. Only retry this stopped handshake.
                self.emit('events', {'event': 'usb_stationary_handshake_retry', 'step': step, 'error': str(error)})
                if stop.wait(.25):
                    return None

    def _renew_usb_observation(self, car, port, stop, xyz, video_tag, generation, reason):
        # disconnect/connect hold operation while joining this worker. Never wait
        # for that lock here: yield so the worker can observe their stop event.
        if not self.operation.acquire(blocking=False):
            return None
        replacement = None
        new_tag = None
        try:
            state = self.motion.snapshot()
            if (stop.is_set() or video_tag != self.stream_tag or state['generation'] != generation or
                    state['scope'] or state['owner'] or state['pending']):
                return None
            new_tag = uuid4().hex
            with self.lock:
                self.connected = False
                self.usb_state = {'phase':'stationary_rehandshake', 'port':port, 'xyz':False}
                self.stream_tag = new_tag
                self.wheels = None
                self.received.clear()
                self.frames.clear()
                self.raws.clear()
                self.desktop_pause = self.road_follow_arm = self.manual_capture_arm = None
            self.emit('events', {'event':'usb_observation_session_renewing', 'reason':reason,
                                 'old_stream':video_tag, 'stream':new_tag, 'motion_granted':False})
            replacement, ack = self._open_stopped_usb(port, stop, xyz, new_tag, existing_car=car)
            self.emit('control', ack)
            state = self.motion.snapshot()
            if state['scope'] or state['owner'] or state['pending']:
                self.motion.stop('USB_SESSION_RENEWAL_ABORTED', revoke=True)
                raise UsbVideoError('静止会话更新期间出现运动请求')
            if state['generation'] != ack['generation']:
                # A user's Stop during the handshake still receives its own ACK.
                self._acknowledge_usb_stop(replacement, state)
            generation = state['generation']
            self.usb_state = {'phase':'connected', 'port':port, 'xyz':xyz, 'motion_mux':True,
                              'image_max_ms':replacement.motion_image_max_ms}
            self.emit('events', {'event':'usb_observation_session_renewed', 'reason':reason,
                                 'stream':new_tag, 'motion_granted':False})
            return replacement, new_tag, generation
        except BaseException as error:
            if new_tag is not None:
                self._end_usb_video(new_tag, error, stop_reason='USB_FAULT')
            if replacement is not None:
                with suppress(Exception):
                    replacement.close()
            raise
        finally:
            self.operation.release()

    def _usb(self, port, stop, xyz, video_tag=None):
        step = 'stationary_open'
        car = None
        try:
            opened = self._open_stopped_usb(port, stop, xyz, video_tag)
            if opened is None:
                return
            car, initial_stop = opened
            if self.road_follow_mode or video_tag:
                self.emit('control', initial_stop)
            self.usb_state = {'phase': 'connected', 'port': port, 'xyz': xyz}
            if video_tag and self.usb_motion_mode:
                self.usb_state['motion_mux'] = True
                self.usb_state['image_max_ms'] = car.motion_image_max_ms
            self.emit('events', {'event': 'usb_connected', 'port': port, 'xyz': xyz})
            generation = initial_stop['generation'] if self.road_follow_mode or video_tag else -1
            if video_tag:
                car.interrupt_requested = lambda: stop.is_set() or self.motion.road_io_cancelled(generation)
            next_drive, next_feedback = 0, monotonic()+.10 if self.road_follow_mode else 0
            last_road_frame = None
            awaiting_road_frame = None
            renew_observation = None
            last_drive_expiry_ns = None
            stopped_session_may_be_retired = False
            next_timing = monotonic()+1
            while not stop.is_set():
                if video_tag and video_tag != self.stream_tag:
                    raise UsbVideoError(self.stream_error or 'USB 图像会话已关闭')
                t = monotonic()
                with self.lock:
                    newest = self.received[-1] if self.received else 0
                    relevant_vision = self.frames[-1] if self.frames else None
                fault = None
                needs_video = not (self.bench_mode or self.ground_check_mode)
                video_gap_max_ns = max(250_000_000, self.road_config.frame_max_ns) if self.road_follow_mode else 250_000_000
                if needs_video and (not self.connected or monotonic_ns()-newest > video_gap_max_ns):
                    fault = 'VIDEO_NOT_FRESH'
                if self.road_follow_mode and not self.road_watch.is_alive():
                    fault = 'ROAD_WATCHDOG_FAULT'
                record_state = self.record.status()
                allowed_record_states = ('recording', 'paused') if self.usb_manual_capture_mode else ('recording',)
                if (record_state['error'] or record_state['overflow'] or
                        ((self.bench_mode or self.ground_check_mode or self.road_follow_mode) and
                         record_state['state'] not in allowed_record_states)):
                    fault = 'RECORDING_FAULT'
                motion = self.motion.snapshot(fault=fault)
                if self.usb_manual_capture_mode and fault and motion['scope']:
                    self.motion.stop(fault, revoke=True)
                    motion = self.motion.snapshot()
                if self.road_follow_mode:
                    motion = (self._update_manual_capture(motion, relevant_vision, fault) if self.usb_manual_capture_mode
                              else self._update_road_follow(motion, relevant_vision, fault))
                elif (not self.ground_check_mode and not fault and motion['pending'] and
                        motion['owner'] in ('codex', 'navigation')):
                    if (not relevant_vision or relevant_vision['vision'].get('error') or
                            monotonic_ns()-frame_freshness_start(relevant_vision['meta']) > self.parameters['stale_ms'] * 1e6):
                        fault = 'VISION_NOT_FRESH'
                        motion = self.motion.snapshot(fault=fault)
                if motion['generation'] != generation:
                    step = 'STOP'
                    stop_sent_ns = self._acknowledge_usb_stop(car, motion)
                    generation = motion['generation']
                    stopped_session_may_be_retired = (last_drive_expiry_ns is not None and
                                                     stop_sent_ns >= last_drive_expiry_ns)
                    awaiting_road_frame = None
                    next_drive = 0
                    if (video_tag and self.usb_motion_mode and not motion['scope'] and
                            motion['reason'] in ('ROAD_STATE_DEADLINE','ACTION_DEADLINE','SCOPE_EXPIRED')):
                        renew_observation = motion['reason']
                    if self.video_timing_profile and not motion['scope']:
                        step = 'VIDSTAT'
                        self._board_timing(car)
                        next_timing = monotonic()+1
                if renew_observation:
                    # Block a new Start before touching protocol state. No old
                    # STATUS/IMGNEXT is sent while the operation lock is busy.
                    self.connected = False
                    self.usb_state = {'phase':'stationary_rehandshake', 'port':port, 'xyz':False}
                    step = 'STATIONARY_REHANDSHAKE'
                    renewed = self._renew_usb_observation(car, port, stop, xyz, video_tag,
                                                         generation, renew_observation)
                    if renewed is None:
                        self.changes.wait(.003)
                        continue
                    car, video_tag, generation = renewed
                    # Bind to this worker's live generation cell. A closure in
                    # the helper would retain the old generation after Start.
                    car.interrupt_requested = lambda: stop.is_set() or self.motion.road_io_cancelled(generation)
                    renew_observation = None
                    last_road_frame = awaiting_road_frame = last_drive_expiry_ns = None
                    stopped_session_may_be_retired = False
                    next_feedback = monotonic()+.10
                    continue
                pending = motion['pending']
                remaining = int(1000*(pending['expires_monotonic_s']-monotonic())) if pending else None
                if pending and remaining < 40:
                    self.motion.stop_if_pending(pending, 'ACTION_DEADLINE')
                    continue
                if pending and t >= next_drive and (not self.road_follow_mode or
                                                    pending['visual_frame_id'] != last_road_frame):
                    check = self.motion.snapshot(fault=fault)
                    if check['pending'] is not pending or check['generation'] != generation:
                        continue
                    remaining = int(1000*(pending['expires_monotonic_s']-monotonic()))
                    if remaining < 40:
                        self.motion.stop_if_pending(pending, 'ACTION_DEADLINE')
                        continue
                    ttl = min(self.road_config.lease_ms if self.road_follow_mode else 240, remaining)
                    vision_evidence = {}
                    drive_options = {}
                    if self.road_follow_mode:
                        state_deadline = pending.get('state_deadline_ns')
                        if state_deadline is not None:
                            ttl = min(ttl, (state_deadline - monotonic_ns()) // 1_000_000)
                            if ttl < 40:
                                self.motion.stop_if_pending(pending, 'ROAD_STATE_DEADLINE')
                                continue
                        freshness_start = pending.get('visual_freshness_start_ns', pending['visual_received_ns'])
                        if not self.connected or not 0 <= monotonic_ns()-freshness_start <= self.road_config.frame_max_ns:
                            if self.usb_manual_capture_mode:
                                self.motion.pause_manual_for_image(self.manual_capture_arm['token'] if self.manual_capture_arm else None)
                            else:
                                self.motion.stop_if_pending(pending, 'ROAD_FOLLOW_STALE')
                            continue
                        current = self.get_frame()
                        if not current or current['meta']['frame_id'] != pending['visual_frame_id']:
                            continue
                        if not self.motion.road_dispatch(pending):
                            self.changes.wait(.003)
                            continue
                        drive_options = {'interrupt':lambda: self.motion.road_io_cancelled(generation),
                                         'written':lambda: self.motion.road_written(generation)}
                        # The audited board suspends video if its remaining lease is shorter than a video step.
                        last_road_frame = pending['visual_frame_id']
                        vision_evidence = {'visual_frame_id': last_road_frame,
                                           'visual_received_ns':pending['visual_received_ns'], 'wire_ttl_ms':ttl,
                                           'wire_send_started_ns':monotonic_ns(),
                                           'road_state':pending['road_state'], 'command_source':pending['command_source'],
                                           'state_deadline_ns':state_deadline}
                        if self.usb_manual_capture_mode:
                            vision_evidence.update(input_source='keyboard', manual_intent_id=pending['manual_intent_id'],
                                                  manual_keys=pending['manual_keys'], owner='manual')
                        if video_tag:
                            vision_evidence['visual_freshness_start_ns'] = freshness_start
                    try:
                        step = 'DRIVE_XY'
                        arguments = car.drive_xyz(pending['speeds'], motion['scope'].signs, ttl, **drive_options)
                    except DriveInterrupted:
                        self.emit('control', {'event':'drive_reply_preempted', 'request_id':pending['request_id'],
                                             'generation':generation, **vision_evidence})
                        continue
                    if self.road_follow_mode:
                        self.motion.road_acknowledged(generation)
                        last_drive_expiry_ns = min(
                            vision_evidence['wire_send_started_ns']+ttl*1_000_000,
                            freshness_start+self.road_config.frame_max_ns)
                    self.emit('control', {'event': 'drive_acknowledged', 'request_id': pending['request_id'],
                                         'generation': generation, 'si': pending['speeds'],
                                         'vendor_lr_fb_turn': arguments, **vision_evidence})
                    next_drive = t+(self.road_config.dispatch_ms/1000 if self.road_follow_mode else .08)
                    if self.road_follow_mode:
                        continue
                parked = (not self.road_follow_mode or
                          (not motion['owner'] and not pending) or
                          (self.usb_manual_capture_mode and not pending and not motion.get('manual_intent')) or
                          (not motion['scope'] and
                                                       not self.motion.road_io_cancelled(generation))
                          )
                if t >= next_feedback and parked:
                    step = 'STATUS'
                    try:
                        self._wheel_feedback(car)
                        stopped_session_may_be_retired = False
                    except DriveInterrupted:
                        continue
                    except UsbVideoError as error:
                        state = self.motion.snapshot()
                        if (video_tag and self.usb_motion_mode and stopped_session_may_be_retired and
                                str(error) == 'USB 控制回执超时' and state['generation'] == generation and
                                not state['scope'] and not state['owner'] and not state['pending']):
                            # A late soft-pause STOP may also have used the
                            # retired STOP-only identity. One fresh handshake
                            # must validate the link; all other faults propagate.
                            self.emit('events', {'event':'usb_status_after_expired_stop_timeout',
                                                 'error':str(error), 'generation':generation,
                                                 'original_stop_reason':state['reason']})
                            renew_observation = 'STATUS_AFTER_EXPIRED_STOP'
                            continue
                        raise
                    next_feedback = t + (.035 if self.bench_mode and pending else .10)
                if self.video_timing_profile and parked and not motion['scope'] and t >= next_timing:
                    step = 'VIDSTAT'
                    self._board_timing(car)
                    next_timing = monotonic()+1
                if video_tag:
                    # Refresh the board's motion deadline with the delivered frame before asking for the next one.
                    expected_owner = 'manual' if self.usb_manual_capture_mode else 'navigation'
                    if (self.usb_motion_mode and motion['owner'] == expected_owner and awaiting_road_frame and
                            (not self.usb_manual_capture_mode or motion.get('manual_intent')) and
                            last_road_frame != awaiting_road_frame[0]):
                        if monotonic_ns() >= awaiting_road_frame[1]:
                            arm = self.manual_capture_arm if self.usb_manual_capture_mode else self.road_follow_arm
                            if arm:
                                if self.usb_manual_capture_mode:
                                    self.motion.pause_manual_for_image(arm['token'])
                                else:
                                    self.motion.stop_if_owner(arm['token'], 'VISION_NOT_FRESH')
                        else:
                            self.changes.wait(.003)
                            self.changes.clear()
                        continue
                    step = 'IMGNEXT'
                    try:
                        frame = car.video_step()
                    except UsbVideoError as error:
                        # A camera capture may miss its first-fragment budget
                        # before the older delivered frame reaches its age limit.
                        # Stop and cancel that capture once, retaining only live
                        # human input. Corrupt/mid-frame packets and real video
                        # outages still follow the hard fault path below.
                        arm = self.manual_capture_arm
                        if (self.usb_manual_capture_mode and arm and
                                str(error) == 'USB 图像分片超时' and
                                car.in_flight_image()['stage'] == 'waiting_first_fragment' and
                                newest and 0 <= monotonic_ns()-newest <= 250_000_000 and
                                self.motion.pause_manual_for_image(arm['token'])):
                            continue
                        raise
                    if frame and not stop.is_set() and not self.motion.road_io_cancelled(generation):
                        identity = self._frame(video_tag, frame.jpeg, 'jpg', frame.received_ns, frame.camera_id, None,
                                               usb_frame=frame)
                        arm = self.manual_capture_arm if self.usb_manual_capture_mode else self.road_follow_arm
                        capture_after = (motion['manual_intent']['started_ns'] if self.usb_manual_capture_mode and
                                         motion.get('manual_intent') else arm['started_ns'] if arm else 0)
                        if (self.usb_motion_mode and identity and arm and frame.requested_ns > capture_after and
                                (not self.usb_manual_capture_mode or motion.get('manual_intent'))):
                            awaiting_road_frame = identity, frame.requested_ns + self.road_config.frame_max_ns
                    continue
                self.changes.wait(.003 if self.road_follow_mode and motion['scope'] else .015)
                self.changes.clear()
            step = 'STOP'
            if video_tag:
                self._acknowledge_usb_stop(car, self.motion.snapshot())
            else:
                car.stop()
        except Exception as error:
            # Release motion authority before doing any blocking serial cleanup.
            with self.lock:
                self.usb_state = {'phase':'fault', 'port':port, 'xyz':False, 'error':str(error), 'operation':step}
                self.wheels = None
                if not video_tag or video_tag == self.stream_tag:
                    self.motion.stop('USB_FAULT', revoke=True)
            if video_tag:
                self._end_usb_video(video_tag, error)
            self.emit('events', {'event': 'usb_fault', 'error': self.usb_state['error'], 'operation':step})
            if video_tag:
                if isinstance(error, UsbVideoError) and error.sample:
                    ticket = self.record.mark_frame()
                    self.record.offer('events', {'event':'usb_video_rejected_bytes', 'stream':video_tag,
                                                 'error':str(error), 'sha256':sha256(error.sample).hexdigest()},
                                      recording_id=ticket,
                                      content=(f'raw_frames/usb_rejected_{uuid4().hex[:12]}.bin', error.sample))
                if car is not None:
                    try:
                        self._acknowledge_usb_stop(car, self.motion.snapshot())
                    except (RuntimeError, OSError) as stopped_error:
                        self.emit('events', {'event':'usb_stop_not_acknowledged', 'error':str(stopped_error)})
        finally:
            if car is not None:
                with suppress(Exception):
                    car.close()
            if video_tag:
                self._end_usb_video(video_tag)

    def _acknowledge_usb_stop(self, car, motion):
        observation = {}
        if self.usb_motion_mode and motion['reason'] == 'VISION_NOT_FRESH':
            observation['usb_image_before_stop'] = car.in_flight_image()
        start = monotonic_ns()
        car.stop()
        self.emit('control', {'event':'stop_acknowledged', 'reason':motion['reason'],
                              'generation':motion['generation'], 'request_id':motion['stopped_request_id'],
                              'wire_send_started_ns':start, **observation})
        return start

    def _wheel_feedback(self, car):
        start = monotonic_ns()
        old = car.wheel_speeds()
        self.wheels = {**now(), 'request_ns': start, 'wheel_cm_s_fl_fr_rl_rr': [old[i] for i in (0, 2, 1, 3)],
                       'wheel_cm_s_vendor': old, 'board_sample_ns': None, 'continuous_angles_rad': None}
        self.record.offer('wheel_feedback', self.wheels)

    def _board_timing(self, car, profile=None):
        self.board_video_timing = {**now(), 'profile':self.video_timing_profile, **car.video_timing(profile)}
        self.emit('events', {'event':'board_video_timing', **self.board_video_timing})

    def _update_road_follow(self, motion, entry, fault):
        arm = self.road_follow_arm
        if not arm or motion['scope'] is not arm['scope'] or motion['owner'] != 'navigation':
            return motion
        pending = motion['pending']
        decision = (entry or {}).get('road_follow')
        stamp = monotonic_ns()
        meta = (entry or {}).get('meta', {})
        active_decision = decision and decision['trial_id'] == arm['id']
        if not fault and not pending and not active_decision:
            # The frame shown at arming can never move the car. Wait at zero for its successor.
            if stamp-arm['started_ns'] < self.road_config.first_frame_ms * 1_000_000:
                return motion
            self.motion.stop_if_owner(arm['token'], 'FIRST_VISUAL_FRAME_TIMEOUT')
            return self.motion.snapshot()
        if (fault or not active_decision or not decision['command_source'] or meta['source'] not in LIVE_CAMERA_SOURCES or
                meta['stream'] != arm['stream'] or
                not 0 <= stamp-frame_freshness_start(meta) <= self.road_config.frame_max_ns):
            reason = fault or (decision['state'] if active_decision and not decision['command_source'] else 'VISION_NOT_FRESH')
            self.motion.stop_if_owner(arm['token'], reason)
            return self.motion.snapshot()
        if pending and meta['frame_id'] <= pending['visual_frame_id']:
            return motion
        vx, _, yaw = decision['proposal_si']
        forward_cap, _, yaw_cap = arm['scope'].max_si
        turn_caps = arm['scope'].turn_max_si
        if decision['state'] == 'TURN' and is_turn_control_source(decision, meta) and turn_caps:
            scale = max(1., abs(vx)/turn_caps[0], abs(yaw)/turn_caps[2])
        else:
            scale = max(1., hypot(vx/forward_cap, yaw/yaw_cap))
        try:
            self.motion.command(arm['token'], (vx/scale, 0., yaw/scale), arm['scope'].maximum_action_s,
                                visual_frame=meta, road_decision=decision)
        except ValueError:
            self.motion.stop_if_owner(arm['token'], 'ROAD_FOLLOW_FRAME_REJECTED')
        return self.motion.snapshot()

    def claim_manual_capture(self, owner):
        if not self.usb_manual_capture_mode or owner != 'manual':
            raise ValueError('USB 人工采景只接受人工控制者')
        with self.operation:
            state = self.motion.snapshot()
            scope = state['scope']
            frame = self.get_frame()
            wheels = self.wheels
            stamp = monotonic_ns()
            last_stop = self.last_control or {}
            stop_after = (last_stop.get('host_monotonic_ns', 0) if last_stop.get('event') in
                          ('stop_requested', 'stop_acknowledged') else 0)
            if (not scope or scope.phase != USB_MANUAL_CAPTURE_PHASE or not self.road_watch.is_alive() or
                    self.record.status()['state'] not in ('recording', 'paused') or not self.connected or
                    not self.usb_state.get('motion_mux') or not frame or frame['vision'].get('error') or
                    frame['meta']['source'] != 'car_usb' or frame['meta']['stream'] != self.stream_tag or
                    not 0 <= stamp-frame_freshness_start(frame['meta']) <= self.road_config.frame_max_ns or
                    not wheels or any(wheels['wheel_cm_s_vendor']) or wheels['host_monotonic_ns'] < stop_after or
                    not 0 <= stamp-wheels['host_monotonic_ns'] <= 250_000_000):
                raise ValueError('人工采景需要已批人工授权、录制、运动USB新图及近期零速反馈')
            token = self.motion.claim('manual', expected_scope=scope)
            self.manual_capture_arm = {'scope':scope, 'token':token, 'started_ns':stamp,
                                       'stream':self.stream_tag, 'id':uuid4().hex}
            self.emit('events', {'event':'manual_capture_armed', 'after_frame_id':frame['meta']['frame_id'],
                                 'input_source':'keyboard', 'manual_turn_direction':scope.manual_turn_direction})
            return token

    def submit_manual_intent(self, token, speeds, duration, *, input_source='keyboard', keys=None, request_id=None):
        if self.usb_manual_capture_mode and (not self.connected or self.usb_state.get('phase') == 'fault'):
            raise ValueError(f'USB图传已中断：{self.usb_state.get("error") or self.stream_error or "连接关闭"}；运动已停车')
        arm = self.manual_capture_arm
        if (not self.usb_manual_capture_mode or not arm or arm['token'] != token or
                arm['stream'] != self.stream_tag or self.record.status()['state'] not in ('recording', 'paused')):
            raise ValueError('人工按键输入需要当前已启动的USB采景会话和录制')
        identity = self.motion.submit_manual_intent(token, speeds, duration, input_source=input_source, keys=keys)
        self.changes.set()
        return {'intent_id':identity, 'request_id':None, 'input_source':'keyboard'}

    def enable_manual_capture(self):
        if not self.usb_manual_capture_mode or not self.manual_capture_permit:
            raise ValueError('当前服务没有预批准人工策略')
        motion = self.motion.snapshot()
        frame, wheels = self.get_frame(), self.wheels
        stamp = monotonic_ns()
        if (motion['owner'] or motion['pending'] or motion.get('manual_intent') or
                not frame or frame['vision'].get('error') or not self.connected or
                frame['meta']['source'] != 'car_usb' or
                not 0 <= stamp-frame_freshness_start(frame['meta']) <= self.road_config.frame_max_ns or
                not wheels or any(wheels['wheel_cm_s_vendor']) or
                not 0 <= stamp-wheels['host_monotonic_ns'] <= 250_000_000):
            raise ValueError('请停稳并等待当前USB新图及零速反馈，再由用户启用人工控制')
        result = self.grant(dict(self.manual_capture_permit))
        # NEW_SCOPE sends STOP. Return only after its successor zero-speed
        # sample so the user's next explicit claim need not race that receipt.
        granted_ns = monotonic_ns()
        deadline = monotonic()+.45
        while monotonic() < deadline and not self.closing.is_set():
            wheels = self.wheels
            if (wheels and wheels.get('request_ns', 0) >= granted_ns and
                    not any(wheels['wheel_cm_s_vendor']) and self.motion.snapshot()['scope']):
                return result
            self.closing.wait(.01)
        self.motion.stop('MANUAL_ENABLE_ZERO_FEEDBACK_TIMEOUT', revoke=True)
        raise ValueError('启用后未获得新的零速反馈，请保持停车并重试')

    def _update_manual_capture(self, motion, entry, fault):
        arm = self.manual_capture_arm
        if not arm or motion['scope'] is not arm['scope'] or motion['owner'] != 'manual':
            return motion
        intent = motion.get('manual_intent')
        if not intent:
            return motion
        if intent.get('image_paused') and intent['updated_ns'] <= intent['pause_ns']:
            return motion
        stamp = monotonic_ns()
        meta = (entry or {}).get('meta') or {}
        if (fault or not entry or entry['vision'].get('error') or meta.get('source') != 'car_usb' or
                meta.get('stream') != arm['stream']):
            self.motion.stop_if_owner(arm['token'], fault or 'MANUAL_VISUAL_INVALID')
            return self.motion.snapshot()
        # Each hold starts at zero and must receive a successor image before it can move.
        if frame_freshness_start(meta) <= intent['started_ns']:
            return motion
        if not 0 <= stamp-frame_freshness_start(meta) <= self.road_config.frame_max_ns:
            self.motion.pause_manual_for_image(arm['token'])
            return self.motion.snapshot()
        pending = motion['pending']
        if pending and meta['frame_id'] <= pending['visual_frame_id']:
            return motion
        try:
            self.motion.command(arm['token'], intent['speeds'], arm['scope'].maximum_action_s,
                                visual_frame=meta)
        except ValueError:
            self.motion.stop_if_owner(arm['token'], 'MANUAL_FRAME_REJECTED')
        return self.motion.snapshot()

    def select_road_direction(self, action):
        """Stage the next T trial while parked; never carry a grant across routes."""
        if action not in ('left', 'right'):
            raise ValueError('只支持左转或右转')
        with self.operation:
            route = self.road_config.route
            if not self.road_follow_mode or self.usb_manual_capture_mode or not route or not route.is_west_t:
                raise ValueError('当前不是西入口T口道路试验')
            state = self.motion.snapshot()
            if state['owner'] or state['pending']:
                raise ValueError('运行中不能更改方向，请先停止')
            if route.action == action:
                return {'action': action, 'outlet': route.outlet}
            self.motion.stop('ROUTE_CHANGED', revoke=True)
            with self.vision_lock:
                self.road_config = replace(self.road_config, route=replace(route, action=action))
                self.reader.road_config = self.road_config
                self.road_replay = self.road_replay_key = None
                with self.lock:
                    self.frames.clear()
            self.emit('events', {'event':'road_direction_selected', 'action':action,
                                 'outlet':self.road_config.route.outlet, 'motion_granted':False})
            return {'action':action, 'outlet':self.road_config.route.outlet}

    def begin_desktop_trial(self, cancel):
        """The operator's native Start click confirms this bounded field trial.

        Never called on opening the window, selecting a route or reconnecting.
        Reuse grant/claim/STOP/leases; no serial reconnect or RAM load here.
        """
        state = self.motion.snapshot()
        route = self.road_config.route
        if (not self.road_follow_mode or self.usb_manual_capture_mode or not self.usb_motion_mode
                or not route or not route.is_west_t or route.action not in ('left', 'right')
                or not self.connected or not self.source or self.source['kind'] != 'car_usb'
                or self.usb_state.get('phase') != 'connected' or not self.usb_state.get('motion_mux')
                or state['owner'] or state['pending']):
            raise ValueError('开始需要当前健康USB道路会话且没有其他运行试次')
        frame_max_ms = self.road_config.frame_max_ms
        if frame_max_ms not in (200, 300):
            raise ValueError('桌面点击试次使用已约定200或300ms图龄配置')
        if cancel.is_set():
            return {'armed':False, 'cancelled':True}
        # This is an operator attestation, not a voltage sensor measurement.
        # The preceding isolated-camera session remains isolated until Start.
        self.source = {**self.source, 'stationary':False}
        record_state = self.record.status()['state']
        if record_state == 'idle':
            self.start_recording({'name':'desktop_'+route.action, 'start_source':'operator_desktop_click'})
        elif record_state == 'paused':
            self.pause_recording(False)
        normal_caps = [self.road_config.forward_m_s, 0., self.road_config.normal_yaw_cap_rad_s]
        turn_caps = ([self.road_config.turn_forward_m_s, 0., self.road_config.turn_yaw_rad_s]
                     if self.road_config.turn_forward_m_s > normal_caps[0] or
                     self.road_config.turn_yaw_rad_s > normal_caps[2] else None)
        self.emit('events', {'event':'desktop_start_confirmation', 'route':asdict(route),
                             'max_si':normal_caps, 'scope_seconds':55,
                             'turn_max_si':turn_caps,
                             'frame_max_ms':frame_max_ms, 'confirmation_source':'operator_start_button',
                             'drive_power_and_site_confirmed_by_operator':True})
        document = {'phase':ROAD_FOLLOW_PHASE, 'route':asdict(route),
                    'evidence':'Operator Start click confirms displayed trial limits and field readiness',
                    'area':'REAL_MAP_V1 west inlet to selected north/south branch',
                    'monitor_present':True, 'physical_stop_verified':True,
                    'clearance_verified':True, 'explicit_approval':True,
                    'direction_mapping_reviewed':True, 'turn_position_reviewed':True,
                    'stop_at_turn_position':self.road_config.stop_at_turn_position,
                    'approach_upper_s':self.road_config.approach_timeout_s,
                    'max_si':normal_caps, 'axis_signs':[1,-1,-1],
                    'scope_seconds':55, 'max_action_seconds':55, 'frame_max_ms':frame_max_ms,
                    'stopping_evidence':'Existing same-chassis low-speed STOP records; operator confirms physical stop availability on Start'}
        if turn_caps is not None:
            document['turn_max_si'] = turn_caps
        try:
            if cancel.is_set():
                return {'armed':False, 'cancelled':True}
            self.grant(document)
            granted_ns = monotonic_ns()
            deadline = monotonic()+.75
            waiting_for = '等待授权后的新零速反馈和控制图'
            while not cancel.is_set() and not self.closing.is_set() and monotonic() < deadline:
                wheels = self.wheels
                frame = self.get_frame()
                stamp = monotonic_ns()
                zero_ready = bool(wheels and wheels.get('request_ns', 0) >= granted_ns and
                                  not any(wheels['wheel_cm_s_vendor']) and
                                  0 <= stamp-wheels['host_monotonic_ns'] <= 250_000_000)
                frame_ready = bool(frame and frame['meta'].get('stream') == self.stream_tag and
                                   frame_freshness_start(frame['meta']) >= granted_ns and
                                   0 <= stamp-frame_freshness_start(frame['meta']) <= self.road_config.frame_max_ns)
                if not zero_ready:
                    waiting_for = '等待授权后的新零速反馈'
                elif not frame_ready:
                    waiting_for = f'等待授权后的新控制图（{frame_max_ms}ms以内）'
                else:
                    try:
                        if self.desktop_pause and (frame.get('road_follow') or {}).get('new_trial_available'):
                            return self.begin_road_follow(new_trial=True)
                        return self.begin_road_follow(resume=self.desktop_pause) if self.desktop_pause else self.begin_road_follow()
                    except RoadStartNotReady as error:
                        if not error.retryable:
                            raise
                        waiting_for = str(error)
                self.closing.wait(.01)
            if cancel.is_set():
                self.motion.stop('DESKTOP_PAUSE', revoke=True)
                return {'armed':False, 'cancelled':True}
            raise RoadStartNotReady([waiting_for], retryable=True)
        except RoadStartNotReady as error:
            if cancel.is_set():
                self.motion.stop('DESKTOP_PAUSE', revoke=True)
                return {'armed':False, 'cancelled':True}
            healthy = bool(self.connected and self.usb_state.get('phase') == 'connected')
            keep_pause = healthy and self.desktop_pause is not None
            self.motion.stop('DESKTOP_START_WAIT' if keep_pause or error.retryable and healthy else 'DESKTOP_START_FAILED', revoke=True)
            self.emit('events', {'event':'desktop_start_not_ready','reasons':error.reasons,
                                 'retryable':error.retryable, 'pause_context_preserved':self.desktop_pause is not None})
            raise
        except Exception:
            self.motion.stop('DESKTOP_PAUSE' if cancel.is_set() else 'DESKTOP_START_FAILED', revoke=True)
            raise

    def begin_road_follow(self, *, resume=None, new_trial=False):
        if self.usb_manual_capture_mode:
            raise ValueError('人工采景不启用自动道路跟随或转向')
        with self.operation:
            motion = self.motion.snapshot()
            scope = motion['scope']
            frame = self.get_frame()
            wheels = self.wheels
            stamp = monotonic_ns()
            resume_ok = bool(resume and resume is self.desktop_pause and frame and
                             resume['stream'] == self.stream_tag and resume['route'] == self.road_config.route
                             and frame.get('road_follow', {}).get('resume_available'))
            pause = self.desktop_pause
            new_trial_ok = bool(new_trial is True and resume is None and pause and frame and
                                pause['stream'] == self.stream_tag and pause['route'] == self.road_config.route and
                                frame.get('road_follow', {}).get('new_trial_available') and
                                frame.get('road_follow', {}).get('state') == 'TRACK' and
                                self._start_road_supported(frame, strong=True))
            reasons = []
            retryable = True
            if new_trial and not new_trial_ok:
                reasons.append('当前画面不能确认已回到入口直道，不能开始新试次'); retryable = False
            if not self.road_follow_mode or not self.road_watch.is_alive():
                reasons.append('道路控制服务未就绪'); retryable = False
            if not scope or scope.phase != ROAD_FOLLOW_PHASE:
                reasons.append('本次运动授权已失效'); retryable = False
            if not self.connected or self.usb_state.get('phase') != 'connected' or not self.usb_state.get('xyz'):
                reasons.append('USB/XYZ1连接未就绪'); retryable = False
            if self.record.status()['state'] != 'recording':
                reasons.append('试次录制未启动'); retryable = False
            if not frame:
                reasons.append('尚未收到控制图')
            else:
                if frame['meta'].get('source') not in LIVE_CAMERA_SOURCES or frame['meta'].get('stream') != self.stream_tag:
                    reasons.append('控制图不属于当前相机流'); retryable = False
                age = (stamp-frame_freshness_start(frame['meta']))/1e6
                if not 0 <= age <= self.road_config.frame_max_ms:
                    reasons.append(f'控制图龄{age:.1f}ms，要求≤{self.road_config.frame_max_ms}ms')
                decision = frame.get('road_follow') or {}
                if not resume_ok and not new_trial_ok and (resume is not None or decision.get('pause_context_present') or
                                      decision.get('state') != 'TRACK' or not self._start_road_supported(frame)):
                    why = decision.get('resume_reject_reason')
                    reasons.append('暂停画面与原位置不匹配' if why == 'PAUSE_SCENE_CHANGED' else
                                   '暂停阶段运动预算已用完' if why == 'PAUSED_STAGE_EXPIRED' else
                                   '入口双线采样不足，不能当作新直道起步')
                    retryable = False
            if not wheels:
                reasons.append('尚无零速反馈')
            elif any(wheels['wheel_cm_s_vendor']):
                reasons.append('四轮尚未反馈全零')
            elif not 0 <= stamp-wheels['host_monotonic_ns'] <= 250_000_000:
                reasons.append('零速反馈超过250ms')
            if reasons:
                raise RoadStartNotReady(reasons, retryable=retryable)
            token = self.motion.claim('navigation', expected_scope=scope)
            trial_id = uuid4().hex
            follower = deepcopy(resume['follower']) if resume_ok else RoadFollower(self.road_config)
            if resume_ok:
                follower.resume_after_pause(resume['paused_ns'], stamp)
            self.desktop_pause = None
            self.road_follow_arm = {'scope': scope, 'token': token, 'started_ns': monotonic_ns(),
                                    'stream': frame['meta']['stream'], 'id': trial_id,
                                    'follower': follower}
            self.desktop_last_stop = None
            self.emit('events', {'event': 'road_follow_armed', 'after_frame_id': frame['meta']['frame_id'],
                                 'trial_id': trial_id, 'resumed':resume_ok,
                                 'new_trial_from_entry':new_trial_ok,
                                 'resume_state':follower.state if resume_ok else None})
            self.changes.set()
            return {'armed': True, 'after_frame_id': frame['meta']['frame_id'], 'trial_id': trial_id,
                    'new_trial_from_entry':new_trial_ok}

    def grant(self, document):
        if self.ibvs_model:
            raise ValueError('当前图像反馈会话只记录诊断，运动权限未启用')
        with self.operation, self.lock:
            return self._grant(document)

    def _grant(self, document):
        if self.source and self.source.get('stationary'):
            raise ValueError('当前 USB 图控使用断能台架，不能建立运动授权')
        if self.usb_state.get('phase') != 'connected' or not self.usb_state.get('xyz'):
            raise ValueError('真实授权前需确认当前连接支持 XYZ1')
        if self.usb_motion_mode and (not self.source or self.source['kind'] != 'car_usb' or not self.connected or
                                     not self.stream_tag or not self.usb_state.get('motion_mux')):
            raise ValueError('USB 道路跟随需要当前已核验的运动图控会话和实拍')
        if self.record.status()['state'] not in (('recording', 'paused') if self.usb_manual_capture_mode else ('recording',)):
            raise ValueError('真实运动前须开始记录实验')
        required = ('monitor_present', 'physical_stop_verified', 'clearance_verified', 'explicit_approval', 'direction_mapping_reviewed')
        if any(document.get(key) is not True for key in required):
            raise ValueError('现场、断能、净空、方向映射或明确授权证据缺失')
        phase = document['phase']
        modes = {'bench': ('manual', 'codex'), 'manual_ground': ('manual',), 'codex_ground': ('codex',)}.get(phase)
        if self.usb_manual_capture_mode:
            if (phase != USB_MANUAL_CAPTURE_PHASE or not self.source or self.source['kind'] != 'car_usb' or
                    not isinstance(document.get('stopping_evidence'), str) or not document['stopping_evidence'].strip() or
                    document.get('manual_turn_direction') not in ('left', 'right', 'both') or
                    type(document.get('manual_allow_reverse', False)) is not bool):
                raise ValueError('人工采景须明确本次方向、实际制停证据及USB实拍')
            modes = ('manual',)
        elif self.road_follow_mode:
            if (phase != ROAD_FOLLOW_PHASE or not self.source or self.source['kind'] not in LIVE_CAMERA_SOURCES or
                    not isinstance(document.get('stopping_evidence'), str) or not document['stopping_evidence'].strip()):
                raise ValueError('道路跟随须引用本次低速实际制停证据并使用真实车载图像')
            modes = ('navigation',)
            route = self.road_config.route
            if route and route.layout != 'REAL_MAP_V1':
                raise ValueError('十字夹具仅供离线核验')
            if route and document.get('route') != asdict(route):
                raise ValueError('实车授权须注明与本次配置一致的路口、进入方向及动作')
            if route and route.is_west_t:
                if document.get('stop_at_turn_position', False) is not self.road_config.stop_at_turn_position:
                    raise ValueError('实车授权的候选位置停车模式须与配置一致')
                approach_budget = document.get('approach_upper_s', 4.0)
                if type(approach_budget) not in (int, float) or approach_budget != self.road_config.approach_timeout_s:
                    raise ValueError('实车授权须填写与配置一致的接近上限')
                if not self.road_config.stop_at_turn_position and document.get('turn_position_reviewed') is not True:
                    raise ValueError('实车转向前须记录已完成候选位置的现场检查')
        if self.bench_mode:
            if phase not in ('bench', BENCH_OPERATOR_PHASE) or document.get('wheels_off_ground') is not True:
                raise ValueError('台架服务仅接受已确认四轮离地的台架授权')
            modes = ('bench_operator',) if phase == BENCH_OPERATOR_PHASE else ('bench',)
        if self.ground_check_mode:
            ground_modes = {'ground_check': ('codex',), GROUND_MANUAL_PHASE: ('manual',)}
            if phase not in ground_modes or document.get('bench_operator_stop_verified') is not True:
                raise ValueError('地面核验必须具有已实测的台架人工 STOP 证据')
            modes = ground_modes[phase]
        if modes is None:
            raise ValueError('目前无真实自主导航授权入口')
        caps = vector(document['max_si'])
        turn_caps = None
        if document.get('turn_max_si') is not None:
            route = self.road_config.route
            if (phase != ROAD_FOLLOW_PHASE or not route or not route.is_west_t or
                    route.action not in ('left', 'right')):
                raise ValueError('TURN阶段授权仅适用于真实T口道路导航')
            turn_caps = vector(document['turn_max_si'])
            if (turn_caps != (self.road_config.turn_forward_m_s, 0., self.road_config.turn_yaw_rad_s) or
                    not 0 < turn_caps[0] <= .06 or not 0 < turn_caps[2] <= .26):
                raise ValueError('TURN阶段限速须与配置一致，前进≤0.06m/s、旋转≤0.26rad/s')
        if phase == USB_MANUAL_CAPTURE_PHASE:
            if not (0 <= caps[0] <= .02 and caps[1] == 0 and 0 < caps[2] <= .13):
                raise ValueError('人工USB采景上限为前进2 cm/s、横移0及旋转0.13 rad/s')
        elif phase == ROAD_FOLLOW_PHASE:
            if not (0 < caps[0] <= .03 and caps[1] == 0 and 0 < caps[2] <= .15):
                raise ValueError('道路跟随上限为前进 3 cm/s、横移 0 和旋转 0.15 rad/s')
            if (self.road_config.turn_forward_m_s > caps[0] or self.road_config.turn_yaw_rad_s > caps[2]) and turn_caps is None:
                raise ValueError('较高TURN速度需要单独填写turn_max_si授权')
            cruise = self.road_config.approach_cruise_m_s
            if cruise is not None and (document.get('approach_cruise_m_s') != cruise or cruise > caps[0]):
                raise ValueError('授权须明确包含配置所用的分段接近速度')
        elif any(not 0 < value <= limit for value, limit in zip(caps, (.20, .20, pi/2))):
            raise ValueError('已批准速度上界无效')
        signs = tuple(document['axis_signs'])
        approval_s, maximum = float(document['scope_seconds']), float(document['max_action_seconds'])
        hold = document.get('manual_hold_seconds') if phase == USB_MANUAL_CAPTURE_PHASE else None
        if phase == USB_MANUAL_CAPTURE_PHASE and (maximum > .22 or type(hold) not in (int, float) or
                not 0 < hold <= min(15., approval_s)):
            raise ValueError('人工采景按键死手至多220 ms，单次持续按住总上限须明确且不超过15秒')
        if (len(signs) != 3 or any(type(v) is not int or v not in (-1, 1) for v in signs) or
                not .05 <= maximum <= approval_s <= 3600 or not document['evidence'] or not document['area']):
            raise ValueError('授权文件的方向、有效期或区域不完整')
        if self.bench_mode and (maximum > .75 or any(cap > limit for cap, limit in zip(caps, (.04,.04,.25)))):
            raise ValueError('台架软件上限为 4 cm/s、0.25 rad/s 和每次 0.75 秒，现场可进一步限低')
        if self.ground_check_mode and (maximum > .85 or any(cap > limit for cap, limit in zip(caps, (.03,.03,.15)))):
            raise ValueError('地面核验软件上限为 3 cm/s、0.15 rad/s 和每次 0.85 秒')
        if self.road_follow_mode and signs != AXIS_SIGNS:
            raise ValueError('道路跟随需要实测方向映射')
        if (self.road_follow_mode and self.road_config.frame_max_ms > 100 and
                document.get('frame_max_ms') != self.road_config.frame_max_ms):
            raise ValueError('放宽帧龄上限需要当前授权明确填写同一 frame_max_ms')
        margin = document.get('visual_pause_margin', False)
        if type(margin) is not bool or (margin and (not self.road_follow_mode or maximum > .55)):
            raise ValueError('间歇视觉段使用道路专用授权，每段至多 0.55 秒')
        if phase not in ('bench', BENCH_OPERATOR_PHASE, 'ground_check', GROUND_MANUAL_PHASE, ROAD_FOLLOW_PHASE, USB_MANUAL_CAPTURE_PHASE) and document.get('measured_calibration_and_stopping') is not True:
            raise ValueError('地面运动需要方向、速度及制停验收证据')
        self.motion.grant(Scope(str(document['evidence']), phase, monotonic()+approval_s, caps, signs, maximum,
                                str(document['area']), modes, margin,
                                document.get('manual_turn_direction') if phase == USB_MANUAL_CAPTURE_PHASE else None, hold,
                                document.get('manual_allow_reverse', False) if phase == USB_MANUAL_CAPTURE_PHASE else False,
                                turn_caps))
        if self.usb_manual_capture_mode:
            self.emit('events', {'event':'manual_capture_scope_evidence', 'input_source':'keyboard',
                                 'manual_turn_direction':document['manual_turn_direction'],
                                 'manual_hold_seconds':hold, 'max_si':caps, 'key_deadman_max_s':maximum,
                                 'manual_allow_reverse':document.get('manual_allow_reverse', False),
                                 'frame_max_ms':self.road_config.frame_max_ms,
                                 'stopping_evidence':document['stopping_evidence']})
        elif self.road_follow_mode:
            self.emit('events', {'event':'road_follow_stopping_evidence', 'evidence': document['stopping_evidence'],
                                 'max_si':caps, 'turn_max_si':turn_caps, 'max_action_seconds':maximum, 'visual_pause_margin':margin,
                                 'stop_at_turn_position':self.road_config.stop_at_turn_position,
                                 'turn_position_reviewed':document.get('turn_position_reviewed', False),
                                 'approach_timeout_s':self.road_config.approach_timeout_s,
                                 'approach_cruise_m_s':self.road_config.approach_cruise_m_s,
                                 'frame_max_ms':self.road_config.frame_max_ms})
        return {'motion_granted': True, 'phase': phase}

    def begin_operator_stop_trial(self):
        state = self.status()
        scope = state['motion']['scope']
        wheels = state['wheels']
        if (not self.bench_mode or not scope or scope['phase'] != BENCH_OPERATOR_PHASE or
                state['usb']['phase'] != 'connected' or not state['usb']['xyz'] or
                state['recording']['state'] != 'recording' or not wheels or
                any(wheels['wheel_cm_s_vendor']) or state['host_monotonic_ns'] - wheels['host_monotonic_ns'] > 250_000_000):
            raise ValueError('需要台架单次授权、录制、XYZ1 和近期四轮零速反馈')
        token = self.motion.claim('bench_operator')
        try:
            request_id = self.motion.command(token, BENCH_OPERATOR_SPEEDS, BENCH_OPERATOR_DURATION)
        except ValueError:
            self.motion.release(token)
            raise
        return {'request_id': request_id}

    def start_recording(self, metadata):
        source = self.source or {'kind': 'bench_usb' if self.bench_mode else 'ground_check_usb' if self.ground_check_mode else 'no_source'}
        road_metadata = {}
        if self.road_follow_mode:
            road_config = asdict(self.road_config)
            road_metadata = {'road_follow_config': road_config,
                             'road_follow_config_sha256': sha256(json_data(road_config)).hexdigest()}
        if self.usb_manual_capture_mode:
            road_metadata.update(service_mode='usb_manual_capture', motion_input_source='keyboard',
                                 automatic_navigation_enabled=False)
        with self.record_ops:
            return self.record.begin(uuid4().hex, {**metadata, 'source': source, 'service_session': self.id,
                                     'target': self.target, 'calibration_sha256': self.reader.calibration_id,
                                     'map_sha256': digest(BASELINE/'maps'/'REAL_MAP_V1.json'),
                                     'algorithm_parameters': {**self.parameters, 'two_tape_fallback': self.reader.fallback},
                                     **road_metadata})

    def pause_recording(self, paused):
        with self.record_ops, self.capture_gate:
            if not paused:
                self.record_segment += 1
            self.record.pause(paused)

    def stop_recording(self):
        self.motion.stop('RECORDING_STOP_REQUESTED', revoke=True)
        with self.record_ops:
            if self.usb_state['phase'] == 'connected':
                generation = self.motion.snapshot()['generation']
                deadline = monotonic()+.45
                while monotonic() < deadline:
                    latest = self.last_control or {}
                    if latest.get('event') == 'stop_acknowledged' and latest.get('generation') == generation:
                        break
                    self.closing.wait(.02)
            barrier = Event()
            try:
                with self.capture_gate:
                    self.record.pause(True)
                    if self.worker.is_alive():
                        self.work.put({'barrier': barrier}, timeout=.75)
                    else:
                        barrier.set()
                if not barrier.wait(3):
                    self.emit('events', {'event': 'vision_drain_timeout'})
            except Full:
                self.emit('events', {'event': 'vision_drain_queue_full'})
            self.last_record = self.record.finish()
        return self.last_record

    def status(self):
        with self.lock:
            received = list(self.received)
            current = self.frames[-1] if self.frames else None
            counts = self.counts.copy()
        intervals = [(b-a)/1e6 for a,b in zip(received, received[1:])]
        motion = self.motion.snapshot()
        if motion['scope']:
            motion['scope'] = asdict(motion['scope'])
        manual_policy = motion['scope'] or self.manual_capture_permit or {}
        stamp = monotonic_ns()
        age_ms = (stamp-current['meta']['received_ns'])/1e6 if current else None
        freshness_ms = (stamp-frame_freshness_start(current['meta']))/1e6 if current else None
        return {**now(), 'session': self.id, 'version': VERSION, 'source': self.source, 'bench_mode': self.bench_mode,
                'connected': self.connected, 'stream_error': self.stream_error, 'target': self.target,
                'ground_check_mode': self.ground_check_mode,
                'road_follow_mode': self.road_follow_mode and not self.usb_manual_capture_mode,
                'usb_manual_capture_mode':self.usb_manual_capture_mode,
                'manual_capture': {'turn_direction':manual_policy.get('manual_turn_direction'),
                                   'hold_seconds':manual_policy.get('manual_hold_seconds'),
                                   'allow_reverse':manual_policy.get('manual_allow_reverse', False),
                                   'permission_ready':bool(self.manual_capture_permit),
                                   'intent':motion.get('manual_intent'), 'armed':self.manual_capture_arm is not None},
                'usb_motion_mode':self.usb_motion_mode,
                'road_follow_config': asdict(self.road_config) if self.road_follow_mode else None,
                'board_video_timing': self.board_video_timing,
                'road_follow': current.get('road_follow') if current and self.connected else None,
                'road_follow_last_stop':self.desktop_last_stop,
                'host_receive_fps': 1000*len(intervals)/sum(intervals) if intervals and sum(intervals) > 0 else None,
                'host_interval_ms': distribution(intervals), 'frame_age_ms': age_ms,
                'usb_capture_age_bound_ms': freshness_ms if current and 'capture_requested_ns' in current['meta'] else None,
                'frame_fresh': freshness_ms is not None and self.connected and not current['vision'].get('error') and
                               0 <= freshness_ms <= self.parameters['stale_ms'],
                'cpu_pct_one_core': 100*(process_time()-self.boot_cpu)/max(.001, monotonic()-self.boot_clock),
                'memory': memory_counters(), 'frame': current['meta'] if current else None,
                'vision': current['vision'] if current else None, 'navigation': current['navigation'] if current else None,
                'image_feedback': current.get('image_feedback') if current and self.connected else None,
                'recording': self.record.status(), 'last_recording': self.last_record, 'counts': counts,
                'usb': self.usb_state, 'usb_video': self.usb_video_stats.copy() if self.usb_video_stats else None,
                'wheels': self.wheels, 'last_control': self.last_control, 'motion': motion,
                'sensor_fps': None, 'sensor_drops': None, 'exposure_to_host_latency_ms': None}

    def recent_events(self):
        with self.events_lock:
            return list(self.events)

    def close(self):
        self.disconnect()
        self.closing.set()
        self.worker.join(5)
        if self.road_follow_mode:
            self.road_watch.join(.25)
        if self.record.status()['state'] in ('recording', 'paused'):
            self.stop_recording()
