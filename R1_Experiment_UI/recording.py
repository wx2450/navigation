"""Bounded asynchronous capture and independent timeline/video finalization."""
from collections import Counter
from pathlib import Path
from queue import Full, Queue
import re
from threading import Lock, Thread

from lab_common import VERSION, digest, json_data, now, read_json, save_json

TABLES = ('frames', 'vision', 'control', 'wheel_feedback', 'navigation', 'events')


class Recording:
    def __init__(self, root):
        self.root, self.lock = Path(root), Lock()
        self.open_lock = Lock()
        self.job = None

    def begin(self, identity, metadata):
        with self.open_lock:
            with self.lock:
                if self.job:
                    raise ValueError('已有录制在运行')
            name = re.sub(r'[^\w-]', '_', str(metadata.get('name') or 'experiment'))[:36]
            stamp = now()
            path = self.root / (stamp['host_utc'][:19].replace(':', '') + '_' + identity[:8] + '_' + name)
            path.mkdir(parents=True)
            (path / 'raw_frames').mkdir()
            (path / 'overlays').mkdir()
            job = {'id': identity, 'path': path, 'queue': Queue(maxsize=512), 'pause': False,
                   'accept': True, 'dropped': Counter(), 'counts': Counter(), 'error': None, 'started': stamp}
            save_json(path / 'metadata.json', {**metadata, **stamp, 'version': VERSION, 'recording_id': identity,
                      'timebase': 'host_monotonic_ns', 'camera_exposure_clock': 'UNKNOWN',
                      'data_class': 'engineering'})
            job['thread'] = Thread(target=self._write, args=(job,), name='lab-disk', daemon=True)
            with self.lock:
                self.job = job
            job['thread'].start()
        self.offer('events', {'event': 'recording_started'})
        return str(path)

    def mark_frame(self):
        with self.lock:
            job = self.job
            return job['id'] if job and job['accept'] and not job['pause'] else None

    def status(self):
        with self.lock:
            job = self.job
            return {'state': ('saving' if not job['accept'] else 'paused' if job['pause'] else 'recording') if job else 'idle',
                    'path': str(job['path']) if job else None, 'frames': job['counts']['frames'] if job else 0,
                    'started': job['started'] if job else None, 'error': job['error'] if job else None,
                    'overflow': bool(job and job['dropped'])}

    def pause(self, paused):
        with self.lock:
            if not self.job or not self.job['accept']:
                raise ValueError('当前没有可暂停的录制')
            self.job['pause'] = paused
        self.offer('events', {'event': 'recording_paused' if paused else 'recording_resumed'})

    def offer(self, table, fields, *, recording_id=None, content=None):
        with self.lock:
            job = self.job
            if not job or not job['accept'] or (recording_id is not None and job['id'] != recording_id):
                return False
            try:
                job['queue'].put_nowait((table, {**now(), **fields}, content))
            except Full:
                job['dropped'][table] += 1
                return False
            return True

    @staticmethod
    def _write(job):
        path = job['path']
        streams = {}
        try:
            for table in TABLES:
                streams[table] = (path / f'{table}.jsonl').open('ab')
            while (item := job['queue'].get()) is not None:
                table, row, content = item
                if content is not None:
                    relative, data = content
                    (path / relative).write_bytes(data)
                    row['file'] = relative
                streams[table].write(json_data(row))
                job['counts'][table] += 1
        except Exception as error:
            job['error'] = f'{type(error).__name__}: {error}'
        finally:
            for stream in streams.values():
                stream.close()

    def finish(self, *, video=True):
        self.offer('events', {'event': 'recording_stop_requested'})
        with self.lock:
            job = self.job
            if not job or not job['accept']:
                raise ValueError('当前没有可结束的录制')
            job['accept'] = False
        while job['thread'].is_alive():
            try:
                job['queue'].put(None, timeout=.1)
                break
            except Full:
                continue
        job['thread'].join()
        path = job['path']
        try:
            summary = finalize(path, video=video, errors=job['error'], overflow=dict(job['dropped']))
        finally:
            with self.lock:
                self.job = None
        return {'path': str(path), 'metrics': summary}


def jsonl(path):
    import json

    with path.open('rb') as stream:
        return [json.loads(line) for line in stream]


def make_video(path, rows, fps):
    import cv2
    import numpy as np

    writer = None
    count = 0
    try:
        for image in rows:
            buffer = np.frombuffer(image.read_bytes(), dtype=np.uint8)
            frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            if frame is None or frame.shape != (240, 320, 3):
                continue
            if writer is None:
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (320, 240))
                if not writer.isOpened():
                    raise RuntimeError('OpenCV 无法创建 MP4 文件')
            writer.write(frame)
            count += 1
    finally:
        if writer:
            writer.release()
    return count


def finalize(path, *, video=True, errors=None, overflow=None):
    from host_metrics import distribution

    frames = jsonl(path / 'frames.jsonl')
    vision = jsonl(path / 'vision.jsonl')
    segments = {}
    for row in frames:
        segments.setdefault(row['segment'], []).append(row)
    gaps = [(b['received_ns']-a['received_ns'])/1e6 for group in segments.values() for a, b in zip(group, group[1:])]
    good = [row for row in vision if row.get('file')]
    fps = 1000*len(gaps)/sum(gaps) if gaps and sum(gaps) > 0 else None
    videos = {}
    if video and frames:
        encoded_fps = min(60, max(1, fps or 15))
        try:
            raw_list = [path / row['file'] for row in frames if row.get('file')]
            videos = {'derived_cfr_fps': encoded_fps, 'raw_frames': make_video(path/'raw_video.mp4', raw_list, encoded_fps),
                      'overlay_frames': make_video(path/'vision_video.mp4', [path/row['file'] for row in good], encoded_fps)}
        except (OSError, RuntimeError) as error:
            videos = {'error': str(error)}
    result = {'stored_frames': len(frames), 'decoded_and_analyzed': len(good), 'unpaired_or_failed': len(frames)-len(good),
              'relative_segment_count': len(segments), 'recorded_host_fps': fps,
              'longest_frame_span_s': max(((group[-1]['received_ns']-group[0]['received_ns'])/1e9 for group in segments.values()), default=0),
              'recorded_host_interval_ms': distribution(gaps),
              'v10_processing_ms': distribution([row['vision']['processing_ms'] for row in good]),
              'frozen_road': sum(bool(row['vision'].get('v10_regular')) for row in good),
              'real_candidate_road': sum(bool(row['vision'].get('v10_real')) for row in good),
              'queue_overflow': overflow or {}, 'writer_error': errors, 'video': videos,
              'usb_status_replies': len(jsonl(path/'wheel_feedback.jsonl')),
              'video_faults': sum(row.get('event') == 'video_failed' for row in jsonl(path/'events.jsonl')),
              'sensor_fps': None, 'sensor_drops': None, 'exposure_to_host_ms': None}
    save_json(path/'metrics.json', result)
    meta = read_json(path/'metadata.json')
    (path/'实验报告.md').write_text(f"# {meta.get('name', '实验')}\n\n"
                                f"来源：{meta['source']}。保存 {len(frames)} 帧，完成视觉分析 {len(good)} 帧。\n"
                                f"接收频率为 {fps if fps is not None else 'UNKNOWN'} FPS。"
                                "时间以 JSONL 为准，MP4 为固定帧率派生件。\n", encoding='utf-8')
    checksum(path)
    return result


def checksum(path):
    manifest = path / 'SHA256SUMS.txt'
    files = sorted(file for file in path.rglob('*') if file.is_file() and file != manifest)
    manifest.write_text(''.join(f'{digest(file)}  {file.relative_to(path).as_posix()}\n' for file in files), encoding='utf-8')
