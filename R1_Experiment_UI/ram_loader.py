"""Generate or explicitly load the independent XYZ1 RAM program."""
from hashlib import sha256
from time import monotonic, sleep

from lab_common import ROOT
from hardware_owner import HardwareOwner
from motion import XYZCar
from openmv_link import DebugLink
from wifi_usb import build_source, start_wifi_usb, wait_ready
from usb_inventory import collect


def xyz_source(*, video_timing=False, video_fast=False):
    if video_fast and not video_timing:
        raise ValueError('高频图传候选需要图传调度诊断')
    quality, fps = (28, 20) if video_fast else (40, 15)
    original = build_source('QVGA', quality, fps)
    marker = '"""On-car entry point.'
    guard = 'if receiver.active and clock.ticks_diff(now, receiver.updated) >= LEASE_MS - VIDEO_STEP_LIMIT_MS:'
    if original.count(marker) != 1 or original.count(guard) != 1:
        raise ValueError('原厂组合源码结构与审查版本不同')
    extension = (ROOT/'receiver_xyz.py').read_text(encoding='utf-8')
    scheduler = 'lease = receiver.xyz_ttl or LEASE_MS\n    if receiver.active and clock.ticks_diff(now, receiver.updated) >= lease - VIDEO_STEP_LIMIT_MS:'
    source = original.replace(marker, extension+'\n\n'+marker).replace(guard, scheduler)
    if not video_timing:
        return source
    timing = (ROOT/'video_timing_board.py').read_text(encoding='utf-8')
    timing_marker = 'def configure_station(wifi, credentials):'
    begin = '        next_frame = time.ticks_ms()\n'
    end = '    finally:\n        control.close()'
    if any(source.count(value) != 1 for value in (timing_marker, begin, end)):
        raise ValueError('车端视频循环与已审核版本不同')
    first, tail = source.split(begin, 1)
    _, after = tail.split(end, 1)
    loop = ('        schedule = VideoSchedule(control, time, sensor.snapshot, wifi.display, quality, period)\n'
            '        while True:\n            schedule.tick()\n            delay(3)\n')
    return (first+loop+end+after).replace(timing_marker, timing+'\n\n'+timing_marker, 1)


def usb_video_source(*, motion=False):
    receiver = (ROOT/'vendor'/'usb_receiver.py').read_text(encoding='utf-8').split('\ndef main():', 1)[0]
    xyz = (ROOT/'receiver_xyz.py').read_text(encoding='utf-8')
    bench = (ROOT/'usb_video_board.py').read_text(encoding='utf-8')
    if motion:
        extension = (ROOT/'usb_motion_board.py').read_text(encoding='utf-8')
        return '\n\n'.join((receiver, xyz, bench, extension, 'run_usb_motion()\n'))
    return '\n\n'.join((receiver, xyz, bench, 'run_usb_bench()\n'))


def load_usb_video(*, physically_isolated=False, authorized=False, motion=False, expected_sha256=None):
    if physically_isolated is not True or authorized is not True:
        raise ValueError('USB 图控 RAM 加载需要四电机物理断能和本次明确授权')
    source = usb_video_source(motion=motion)
    fingerprint = sha256(source.encode('utf-8')).hexdigest()
    if (motion or expected_sha256) and fingerprint != expected_sha256:
        raise ValueError('USB RAM 源码 SHA-256 与本次许可不符')
    ready = b'USB_MOTION_READY 119 320 240' if motion else b'USB_BENCH_READY 119 320 240'
    with HardwareOwner():
        ports = {entry['com'] for entry in collect()['candidate_ports']}
        if len(ports) != 1:
            raise ValueError('需要识别到唯一小车，且实验服务已释放 USB')
        port = ports.pop()
        link = DebugLink(port)
        try:
            version = link.version()
            link.execute(source)
            deadline = monotonic()+7
            diagnostic = bytearray()
            while monotonic() < deadline:
                diagnostic.extend(link.output())
                if ready in diagnostic:
                    result = {'port':port, 'firmware':version, 'sensor_id':119, 'stationary':not motion,
                              'width':320, 'height':240, 'source_sha256':fingerprint}
                    if motion:
                        result['camera_startup'] = diagnostic.decode('utf-8', errors='replace').splitlines()
                    return result
                if not link.running():
                    break
                sleep(.12)
            raise RuntimeError('USB RAM 相机未就绪: '+diagnostic.decode('utf-8', errors='replace')[-1200:])
        finally:
            link.close()


def load(*, use_xyz=False, physically_isolated=False, powered_bench=False, authorized=False, video_timing=False,
         video_fast=False):
    if authorized is not True:
        raise ValueError('RAM 加载需要本次明确授权')
    if physically_isolated is not True and (use_xyz is not True or powered_bench is not True):
        raise ValueError('请选择物理断能，或在固定台架上进行 XYZ1 静止核验')
    with HardwareOwner():
        return _load(use_xyz, video_timing, video_fast)


def _load(use_xyz, video_timing=False, video_fast=False):
    ports = {entry['com'] for entry in collect()['candidate_ports']}
    if len(ports) != 1:
        raise ValueError('需要识别到唯一小车串口，且实验服务已释放 USB')
    port = ports.pop()
    if not use_xyz:
        info = start_wifi_usb(port)
        info.pop('ssid', None)
        return info
    source = xyz_source(video_timing=video_timing, video_fast=video_fast)
    link = DebugLink(port)
    try:
        version = link.version()
        link.execute(source)
        sleep(.25)
        settings = wait_ready(link)
        settings.pop('ssid', None)
        if not settings['url'].startswith('http://'):
            settings['url'] = 'http://'+settings['url']
        link.serial.baudrate = 115200
        link.serial.timeout = .02
        link.serial.write_timeout = .2
        sleep(.10)
        with XYZCar(port, transport=link.serial) as vehicle:
            vehicle.stop()
            vehicle.enable_xyz()
            timing = vehicle.video_timing() if video_timing else None
            wheels = []
            for _ in range(3):
                speeds = vehicle.wheel_speeds()
                wheels.append(speeds)
                if any(speeds):
                    raise RuntimeError(f'静止核验检测到非零轮速 {speeds}')
                sleep(.10)
            vehicle.stop()
        return {**settings, 'port': port, 'firmware': version, 'xyz': True,
                'stationary_wheel_cm_s_vendor_order': wheels,
                'source_sha256': sha256(source.encode('utf-8')).hexdigest(), 'video_timing': timing,
                'video_nominal_fps':20 if video_fast else 15, 'jpeg_quality':28 if video_fast else 40}
    finally:
        link.close()
