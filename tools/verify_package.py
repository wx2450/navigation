"""Verify curated files and contiguous original raw evidence without hardware."""
from pathlib import Path
import hashlib,json

ROOT=Path(__file__).resolve().parents[1]
manifest=ROOT/'SHA256SUMS.txt'
for line in manifest.read_text(encoding='utf-8').splitlines():
    expected,name=line.split('  ',1)
    path=ROOT/name
    assert path.is_file(),name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,name
base=ROOT/'evidence/latest_left'
frames=[json.loads(l) for l in (base/'frames.jsonl').open(encoding='utf-8')]
assert [r['frame_id'] for r in frames]==list(range(1743,2161))
assert len({r['stream'] for r in frames})==1
assert all(a['received_ns']<b['received_ns'] for a,b in zip(frames,frames[1:]))
for row in frames:
    assert hashlib.sha256((base/row['file']).read_bytes()).hexdigest()==row['sha256']
print('Package checksums OK; 418 original contiguous real frames OK; no hardware accessed.')
