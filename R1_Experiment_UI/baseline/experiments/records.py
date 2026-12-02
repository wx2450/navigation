"""保留输入、预测、参考标签、回执及异常。"""
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

import numpy as np
from PIL import Image

def encode(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,np.generic):
        return value.item()
    if hasattr(value,"model_dump"):
        return value.model_dump(mode="json")
    raise TypeError(type(value).__name__)

def json_text(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False,default=encode)

def save(path, value):
    pending = path.with_name(path.name+".tmp")
    pending.write_text(json_text(value)+"\n",encoding="utf-8")
    pending.replace(path)

class Run:
    def __init__(self, output, test, source, **meta):
        self.path = output / (test+"_"+uuid4().hex)
        (self.path/"rgb").mkdir(parents=True)
        self.rows = 0
        save(self.path/"run.json",{"schema":"r1.run.v1","test":test,"source":source,
             "run_id":self.path.name,"started_utc":datetime.now(timezone.utc).isoformat(),
             "physical_motor_writes":0,**meta})
        self.stream = (self.path/"records.jsonl").open("x",encoding="utf-8",newline="\n")

    def row(self, *, frame=None, png=None, **payload):
        if frame is not None:
            rel = f"rgb/{self.rows:06d}.png"
            target = self.path/rel
            if png is None:
                Image.fromarray(frame.image).save(target)
            else:
                target.write_bytes(png)
            payload.update(image_path=rel,png_sha256=sha256(target.read_bytes()).hexdigest(),
                           capture_ns=frame.capture_ns,received_ns=frame.received_ns,
                           captured_utc=frame.utc,original_name=frame.original_name,
                           timestamp_kind=frame.timestamp_kind)
        self.stream.write(json_text({"index":self.rows,"logged_ns":perf_counter_ns(),**payload})+"\n")
        self.stream.flush()
        self.rows += 1

    def finish(self, status, **data):
        self.stream.close()
        save(self.path/"result.json",{"status":status,"records":self.rows,**data})

def ground_label(record):
    if not record:
        return None
    y, theta = record["measured_lateral_m"], record["measured_yaw_relative_rad"]
    if not np.isfinite([y,theta]).all() or abs(theta)>=np.pi/2 or not record["method"]:
        raise ValueError("无效独立标签")
    return {**record,"y_g":y,"perception_target":[-y/np.cos(theta),-theta]}

