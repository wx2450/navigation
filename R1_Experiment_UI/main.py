"""Windows R1.5 entry point, programmatic experiments and offline utilities."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import monotonic, sleep
from zipfile import ZIP_DEFLATED, ZipFile
import sys
import webbrowser
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lab_common import ROOT, digest, json_data, read_json, save_json
from lab_api import Client, LocalServer
from lab_service import Lab, replay_inputs
from motion_capture import MotionCapture
from recording import checksum, jsonl
from V10_REAL.road_follow import DEFAULT_ROAD_CONFIG, RoadFollower, load_road_config


def output(value):
    sys.stdout.buffer.write(json_data(value))
    sys.stdout.buffer.flush()


def serve(args):
    lab = Lab(args.data, calibration=args.calibration, fallback=not args.baseline_only,
              car_rotation_deg=args.car_rotation, bench_mode=args.bench, ground_check_mode=args.ground_check,
              ibvs_model=read_json(args.ibvs_model) if args.ibvs_model else None, road_follow_mode=args.road_follow,
              video_timing=args.video_timing, usb_motion=args.usb_motion,
              usb_manual_capture=args.usb_manual_capture,
              manual_permit=read_json(args.manual_permit) if args.manual_permit else None,
              road_config=load_road_config(args.road_config) if args.road_config else None)
    try:
        with LocalServer(args.port, lab) as server:
            if args.replay:
                lab.connect(replay=args.replay, loop=True, rotation_deg=args.replay_rotation)
            elif args.desktop and args.usb_motion:
                # Opening the desktop opts into camera observation, never motion.
                try:
                    lab.connect(usb_video=True, site_confirmed=True, motors_isolated=False)
                except (OSError, RuntimeError, ValueError) as error:
                    lab.stream_error = str(error)
                    lab.emit('events', {'event':'desktop_camera_start_failed', 'error':str(error)})
            output({'ui': server.origin, 'session': lab.id, 'data': str(lab.data), 'motion': 'DISARMED'})
            if not args.no_browser and not args.desktop:
                webbrowser.open(server.origin)
            try:
                if args.desktop:
                    from threading import Thread
                    from desktop_view import run_desktop
                    worker = Thread(target=server.serve_forever, kwargs={'poll_interval': .15}, daemon=True)
                    worker.start()
                    try:
                        run_desktop(lab)
                    finally:
                        server.shutdown()
                        worker.join(timeout=2)
                else:
                    server.serve_forever(poll_interval=.15)
            except KeyboardInterrupt:
                pass
    finally:
        lab.close()


def run_recipe(client, recipe):
    limit = float(recipe['maximum_seconds'])
    if not 1 <= limit <= 2700:
        raise ValueError('实验时长须为 1–2700 秒')
    deadline = monotonic() + limit
    metadata = recipe['metadata']
    required_source = recipe.get('requires_source')
    if required_source and (client.status().get('source') or {}).get('kind') != required_source:
        raise ValueError('当前数据来源不满足实验前置条件')
    actions = recipe.get('steps', [])
    capture = MotionCapture(client) if any(step['action'] == 'motion' for step in actions) else None
    if 'target' in metadata:
        client.call('target', target=metadata['target'])
    start = {'path': capture.path} if capture else client.call('record-start', **metadata)
    steps = []
    finished = None
    error = None
    try:
        for step in actions:
            if monotonic() >= deadline:
                raise RuntimeError('实验达到最大时长')
            action = step['action']
            if action == 'wait':
                period = float(step['seconds'])
                if not 0 <= period <= deadline-monotonic():
                    raise ValueError('等待超出实验时间预算')
                sleep(period)
            elif action == 'note':
                client.call('annotation', text=step['text'])
            elif action == 'observe':
                observations = client.call('observe', count=step.get('count', 1), failures=step.get('failures', False))
                steps.append({'action': action, 'frames': [{'frame_id': row['frame_id'], 'files': row['files']} for row in observations]})
            elif action in ('pause', 'resume'):
                client.call('record-'+action)
            elif action == 'motion':
                receipt = {'action': action}
                steps.append(receipt)
                capture.run(step['speeds'], step['seconds'], deadline, receipt)
            else:
                raise ValueError(f'实验步骤无效 {action}')
    except (ValueError, RuntimeError, OSError) as err:
        error = str(err)
    finally:
        if not capture:
            finished = client.call('record-stop')
    if capture:
        path = Path(capture.path)
        trace = path/f'motion_recipe_{uuid4().hex[:12]}.json'
        result = {'experiment': start, 'metadata': metadata, 'steps': steps, 'error': error,
                  'scope': 'motion_receipts_and_observations', 'passed': error is None,
                  'recording_managed_by_caller': True, 'pending_recording_criteria': recipe.get('criteria', {}),
                  'trace': str(trace)}
        save_json(trace, result)
        if (path/'SHA256SUMS.txt').is_file():
            checksum(path)
        return result
    result = {'experiment': finished or start, 'steps': steps, 'error': error}
    metrics = finished['metrics']
    limits = recipe.get('criteria', {})
    result['criteria'] = {'min_frames': metrics['stored_frames'] >= limits.get('min_frames', 1),
                          'minimum_analyzed': metrics['decoded_and_analyzed'] >= limits.get('minimum_analyzed', 1),
                          'minimum_frame_span_s': metrics['longest_frame_span_s'] >= limits.get('minimum_frame_span_s', 0),
                          'minimum_usb_replies': metrics['usb_status_replies'] >= limits.get('minimum_usb_replies', 0),
                          'no_video_fault': metrics['video_faults'] == 0,
                          'no_writer_failure': not metrics['writer_error'] and not metrics['queue_overflow']}
    result['passed'] = not error and all(result['criteria'].values())
    path = Path(finished['path'])
    save_json(path/'recipe_result.json', result)
    checksum(path)
    return result


def review(folder, output_dir, *, target='HM', calibration=None, rotation_deg=None, road_config=None):
    from V10_REAL.vision import Reader
    from lab_common import atomic

    if road_config and calibration:
        raise ValueError('道路跟随回放使用原像素')
    output_dir.mkdir(parents=True, exist_ok=False)
    reader = Reader(calibration, road_config=road_config or DEFAULT_ROAD_CONFIG)
    inputs = replay_inputs(folder, rotation_deg)
    rotations = {reader.check_rotation(item[3]) for item in inputs}
    rows = []
    follower, last_segment = None, None
    for index, (path, original_ns, segment, rotation) in enumerate(inputs, start=1):
        raw = path.read_bytes()
        fields = {'frame_id': index, 'file': path.name, 'original_received_ns': original_ns, 'sha256': sha256(raw).hexdigest()}
        stamp = original_ns if original_ns is not None else index * 66_666_667
        meta = {'frame_id': index, 'source': 'offline_replay', 'received_ns': stamp}
        if road_config and (follower is None or segment != last_segment):
            follower, last_segment = RoadFollower(road_config), segment
        try:
            image, result, _ = reader.analyze(raw, target, rotation_deg=rotation, road_follow=road_config is not None)
            overlay = output_dir/'overlays'/f'{index:06}.png'
            atomic(overlay, image)
            row = {**fields, 'vision': result, 'overlay': overlay.relative_to(output_dir).as_posix()}
            if follower:
                row['road_follow'] = follower.update(meta, result, stamp)
            rows.append(row)
        except (OSError, ValueError) as error:
            row = {**fields, 'error': str(error)}
            if follower:
                row['road_follow'] = follower.update(meta, row, stamp)
            rows.append(row)
    valid = [row for row in rows if 'vision' in row]
    if road_config:
        states = Counter(row['road_follow']['state'] for row in rows)
        summary = {'source': str(folder), 'scope': 'offline_replay', 'frames': len(rows), 'analyzed': len(valid),
                   'pre_rotation_deg': next(iter(rotations)) if len(rotations) == 1 else None,
                   'road_follow_config': asdict(road_config), 'road_states': dict(states)}
        save_json(output_dir/'comparison.json', {**summary, 'rows': rows})
        checksum(output_dir)
        return summary
    summary = {'source': str(folder), 'scope': 'offline_replay',
               'pre_rotation_deg': next(iter(rotations)) if len(rotations) == 1 else None,
               'rows': rows, 'frames': len(rows), 'analyzed': len(valid),
               'v10_regular': sum(bool(row['vision']['v10_regular']) for row in valid),
               'v10_real': sum(bool(row['vision']['v10_real']) for row in valid),
               'two_tape_fallback': sum(row['vision']['selection'] == 'TWO_TAPE_CANDIDATE' for row in valid),
               'image_plane': sum(row['vision']['image_plane'] is not None for row in valid),
               'detected_named_signs': sum(any(query['direction'] != 'UNKNOWN' for query in row['vision']['signs'].values()) for row in valid),
               'parking_candidates': sum(bool(row['vision']['parking']['box']) for row in valid)}
    save_json(output_dir/'comparison.json', summary)
    checksum(output_dir)
    return {key: value for key,value in summary.items() if key != 'rows'}


def calibrate(args):
    import numpy as np
    from PIL import Image
    from calibration.camera import CalibratedPlane, intrinsics, mounting

    if args.output.exists():
        raise ValueError('请选择新标定版本的文件名')
    images, checks = [], []
    for path, _, _, _ in replay_inputs(args.images, args.rotation):
        with Image.open(path) as sample:
            oriented = sample.transpose(Image.Transpose.ROTATE_180) if args.rotation else sample
            images.append(np.asarray(oriented.convert('RGB')))
        checks.append({'name': path.name, 'sha256': digest(path)})
    result = intrinsics(images, args.columns, args.rows, args.square_mm)
    result.update(observations=checks, provenance=args.provenance, independently_validated=False,
                  pre_rotation_deg=args.rotation)
    if args.mount:
        result['mount'] = mounting(result, read_json(args.mount))
        CalibratedPlane.load(result)
        result['mount_points_sha256'] = digest(args.mount)
    save_json(args.output, result)
    return {'rms_px': result['rms_px'], 'views': len(result['accepted_indices']), 'mount': result.get('mount'),
            'output': str(args.output.resolve()), 'sha256': digest(args.output)}


def export(source, archive):
    source, archive = source.resolve(), archive.resolve()
    if archive.is_relative_to(source):
        raise ValueError('ZIP 须位于源目录外')
    manifest = source/'SHA256SUMS.txt'
    if not manifest.is_file():
        raise ValueError('归档前须完成数据清单')
    files = {}
    for line in manifest.read_text(encoding='utf-8-sig').splitlines():
        expected, name = line.split('  ', 1)
        path = (source/name).resolve()
        if not path.is_relative_to(source) or digest(path) != expected or name in files:
            raise ValueError(f'校验不匹配 {name}')
        files[name] = expected
    with ZipFile(archive, 'x', compression=ZIP_DEFLATED) as out:
        for name in [*files, manifest.name]:
            out.write(source/name, f'{source.name}/{name}')
    with ZipFile(archive) as check:
        members = {f'{source.name}/{name}' for name in [*files, manifest.name]}
        if (check.testzip() is not None or len(check.namelist()) != len(members) or set(check.namelist()) != members or
                check.read(f'{source.name}/{manifest.name}') != manifest.read_bytes()):
            raise ValueError('ZIP 校验失败')
        for name, expected in files.items():
            if sha256(check.read(f'{source.name}/{name}')).hexdigest() != expected:
                raise ValueError(f'ZIP 成员校验失败 {name}')
    fingerprint = digest(archive)
    archive.with_suffix(archive.suffix+'.sha256').write_text(f'{fingerprint}  {archive.name}\n', encoding='utf-8')
    return {'archive': str(archive), 'sha256': fingerprint, 'verified_files': len(files)}


def arguments():
    cli = argparse.ArgumentParser(description='R1.5 实车导航综合实验平台')
    sub = cli.add_subparsers(dest='command', required=True)
    service = sub.add_parser('serve', help='启动实验服务和中文界面')
    service.add_argument('--port', type=int, default=8765)
    service.add_argument('--data', type=Path, default=ROOT/'data')
    service.add_argument('--calibration', type=Path)
    service.add_argument('--replay', type=Path)
    service.add_argument('--car-rotation', type=int, choices=(0, 180), help='车载视觉输入转正角度')
    service.add_argument('--replay-rotation', type=int, choices=(0, 180), help='覆盖录制回放的视觉转正角度')
    service.add_argument('--no-browser', action='store_true')
    service.add_argument('--desktop', action='store_true', help='只显示视频、接收帧率和运动状态的原生桌面窗口')
    service.add_argument('--baseline-only', action='store_true')
    operating_mode = service.add_mutually_exclusive_group()
    operating_mode.add_argument('--bench', action='store_true', help='启动只接受架空台架动作的服务')
    operating_mode.add_argument('--ground-check', action='store_true', help='启动独立低速地面核验及非视觉导航采景服务')
    operating_mode.add_argument('--ibvs-model', type=Path, help='启动仅记录新帧反馈的图像空间诊断服务')
    operating_mode.add_argument('--road-follow', action='store_true', help='启动默认未授权的低速道路跟随服务')
    operating_mode.add_argument('--usb-manual-capture', action='store_true', help='启动默认未授权的USB人工按键采景服务')
    service.add_argument('--road-config', type=Path, help='道路跟随参数或覆盖配置 JSON')
    service.add_argument('--video-timing', choices=('base','retry'), help='使用经授权加载的 XYZ1 图传调度诊断')
    service.add_argument('--usb-motion', action='store_true', help='道路跟随使用已核验的 USB 运动 RAM 程序')
    service.add_argument('--manual-permit', type=Path, help='USB人工采景预批准策略；仅用户点击启用才授权')
    call = sub.add_parser('call', help='程序化调用已启动服务')
    call.add_argument('operation')
    call.add_argument('--port', type=int, default=8765)
    payload = call.add_mutually_exclusive_group()
    payload.add_argument('--json')
    payload.add_argument('--file', type=Path)
    run = sub.add_parser('run', help='执行和评价已定义实验')
    run.add_argument('recipe', type=Path)
    run.add_argument('--port', type=int, default=8765)
    bench = sub.add_parser('bench-pulse', help='在已授权的台架服务上执行一段有界点动')
    bench.add_argument('--speeds', nargs=3, type=float, required=True, metavar=('VX', 'VY', 'OMEGA'))
    bench.add_argument('--seconds', type=float, required=True)
    bench.add_argument('--port', type=int, default=8765)
    replay = sub.add_parser('replay', help='同帧比较冻结 V10 和 V10_REAL')
    replay.add_argument('folder', type=Path)
    replay.add_argument('output', type=Path)
    replay.add_argument('--target', choices=('HM','GS'), default='HM')
    replay.add_argument('--calibration', type=Path)
    replay.add_argument('--rotation', type=int, choices=(0, 180), help='覆盖录制回放的视觉转正角度')
    replay.add_argument('--road-follow', action='store_true', help='使用服务同一套道路跟随逻辑')
    replay.add_argument('--road-config', type=Path, help='道路跟随参数或覆盖配置 JSON')
    cal = sub.add_parser('calibrate', help='复用冻结 R1 标定工具')
    cal.add_argument('images', type=Path)
    cal.add_argument('output', type=Path)
    cal.add_argument('--columns', type=int, required=True)
    cal.add_argument('--rows', type=int, required=True)
    cal.add_argument('--square-mm', type=float, required=True)
    cal.add_argument('--mount', type=Path)
    cal.add_argument('--rotation', type=int, choices=(0, 180), default=0, help='棋盘图及外参像素使用的视觉朝向')
    cal.add_argument('--provenance', required=True)
    bundle = sub.add_parser('export', help='导出并复核离线证据')
    bundle.add_argument('source', type=Path)
    bundle.add_argument('archive', type=Path)
    ram = sub.add_parser('ram', help='车端脚本文本生成或本次有明确许可时 RAM 加载')
    ram.add_argument('--source', type=Path, help='离线生成 XYZ1 脚本')
    choices = ram.add_mutually_exclusive_group()
    choices.add_argument('--original', action='store_true')
    choices.add_argument('--xyz', action='store_true')
    choices.add_argument('--usb-video', action='store_true', help='选择已验证的静止 USB 图控 RAM 程序')
    choices.add_argument('--usb-motion', action='store_true', help='选择独立的 USB 运动 RAM 程序')
    ram.add_argument('--video-timing', action='store_true', help='选择独立的 XYZ1 图传调度诊断脚本')
    ram.add_argument('--video-fast', action='store_true', help='诊断脚本采用 QVGA、JPEG 28、目标 20 FPS')
    setup = ram.add_mutually_exclusive_group()
    setup.add_argument('--physically-isolated', action='store_true')
    setup.add_argument('--powered-bench', action='store_true', help='固定台架上的已授权 XYZ1 静止核验')
    ram.add_argument('--authorize-ram-load', action='store_true')
    ram.add_argument('--expected-sha256', help='核对本次明确许可的 RAM 源码 SHA-256')
    return cli.parse_args()


def main():
    args = arguments()
    if args.command == 'serve':
        serve(args)
        return 0
    if args.command == 'call':
        import json

        client = Client(args.port)
        if args.operation in ('status', 'events'):
            output(getattr(client, args.operation)())
        else:
            data = read_json(args.file) if args.file else json.loads(args.json or '{}')
            output(client.call(args.operation, **data))
    elif args.command == 'run':
        result = run_recipe(Client(args.port), read_json(args.recipe))
        output(result)
        return int(not result['passed'])
    elif args.command == 'bench-pulse':
        from bench import run_bench_pulse

        result = run_bench_pulse(Client(args.port), args.speeds, args.seconds)
        output(result)
        return int(not result['passed'])
    elif args.command == 'replay':
        if args.road_config and not args.road_follow:
            raise ValueError('道路参数配置与 --road-follow 配合使用')
        output(review(args.folder, args.output, target=args.target, calibration=args.calibration,
                      rotation_deg=args.rotation,
                      road_config=load_road_config(args.road_config) if args.road_follow else None))
    elif args.command == 'calibrate':
        output(calibrate(args))
    elif args.command == 'export':
        output(export(args.source, args.archive))
    elif args.command == 'ram':
        from ram_loader import load, load_usb_video, usb_video_source, xyz_source

        usb_profile = args.usb_video or args.usb_motion
        if usb_profile and (args.video_timing or args.video_fast or args.powered_bench):
            raise ValueError('USB 图控台架使用独立 RAM 配置，加载需要驱动供电物理断开')
        if args.video_timing and args.original:
            raise ValueError('图传调度诊断仅支持 XYZ1')
        if args.video_fast and not args.video_timing:
            raise ValueError('高频图传候选需要 --video-timing')
        if args.source:
            with args.source.open('x', encoding='utf-8', newline='\n') as script:
                script.write(usb_video_source(motion=args.usb_motion) if usb_profile else
                             xyz_source(video_timing=args.video_timing, video_fast=args.video_fast))
            output({'source': str(args.source.resolve()), 'sha256': digest(args.source)})
        elif usb_profile:
            output(load_usb_video(physically_isolated=args.physically_isolated, authorized=args.authorize_ram_load,
                                  motion=args.usb_motion, expected_sha256=args.expected_sha256))
        elif args.xyz or args.original:
            output(load(use_xyz=args.xyz, physically_isolated=args.physically_isolated,
                        powered_bench=args.powered_bench, authorized=args.authorize_ram_load, video_timing=args.video_timing,
                        video_fast=args.video_fast))
        else:
            raise ValueError('请选择离线生成、原厂恢复或经授权加载 XYZ1')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, KeyError, TypeError, ValueError) as error:
        output({'error': str(error), 'type': type(error).__name__})
        raise SystemExit(1)
