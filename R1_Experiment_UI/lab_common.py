"""Portable package paths and JSON/time conventions."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic_ns
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / 'baseline'
sys.path[:0] = [str(BASELINE), str(ROOT / 'vendor')]
VERSION = 'R1.5-V1.0'


def now():
    return {'host_monotonic_ns': monotonic_ns(), 'host_utc': datetime.now(timezone.utc).isoformat()}


def json_data(value):
    def numpy_scalar(number):
        if type(number).__module__ == 'numpy' and hasattr(number, 'tolist'):
            return number.tolist()
        raise TypeError(f'Unsupported JSON type {type(number).__name__}')

    return (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'), default=numpy_scalar) + '\n').encode('utf-8')


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.r1-{uuid4().hex[:12]}.tmp')
    try:
        temp.write_bytes(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, object_):
    atomic(path, json_data(object_))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))
