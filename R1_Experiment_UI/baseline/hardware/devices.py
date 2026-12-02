"""无运动现场入口及明确禁止真实电机的 R1 合同。"""
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns
from typing import Protocol

import cv2
import numpy as np
from PIL import Image

from navigation.control import limit_wheel_speeds
from navigation.fusion import Wheel
from navigation.plant import ZERO

class Blocked(RuntimeError):
    """缺少必要硬件或授权。"""

@dataclass(frozen=True)
class Request:
    sequence: int
    created_ns: int
    expires_ns: int
    wheel_rad_s: tuple[float,float,float,float]

@dataclass(frozen=True)
class Receipt:
    sequence: int
    status: str
    received_ns: int
    accepted_rad_s: tuple[float,float,float,float]
    source: str

class MotorTransport(Protocol):
    def read_encoder(self) -> Wheel:
        """规范轮序，发布真实时标、连续角度和实测角速度。"""
        ...
    def request(self, command: Request) -> Receipt:
        """提交限时请求，返回设备回执，保证过期请求永不执行。"""
        ...
    def emergency_stop(self) -> None:
        """实现独立撤销、锁存与实际接入的停机制式。"""
        ...

def real_motor():
    raise Blocked("REAL_MOTOR_BLOCKED: 主控/驱动/编码器协议和实车授权缺失")

class MockMotor:
    def __init__(self, kinematics):
        self.kinematics = kinematics
        self.wheel = Wheel(0,(0.,)*4,(0.,)*4)
        self.sequence = 0
        self.stopped = False
        self.stop_reason = None

    def tick(self, proposed, capture_ns, now_ns, *, frame_budget_ns=100_000_000):
        if self.stopped:
            raise Blocked("MOCK_ESTOP_LATCHED")
        if not 0 <= now_ns-capture_ns <= frame_budget_ns:
            self.emergency_stop("STALE_OR_FUTURE_FRAME")
            raise Blocked(self.stop_reason)
        angles = self.kinematics.inverse(proposed)
        checked = limit_wheel_speeds(angles,(10.,)*4,self.kinematics)
        request = Request(self.sequence,now_ns,capture_ns+frame_budget_ns,checked.applied_wheel_speeds_rad_s)
        receipt = Receipt(request.sequence,"ACCEPTED_VIRTUAL",now_ns,request.wheel_rad_s,"mock")
        self.sequence += 1
        previous = self.wheel
        self.wheel = Wheel(previous.ms+20,
                           tuple(a+w*.020 for a,w in zip(previous.angles,receipt.accepted_rad_s,strict=True)),
                           receipt.accepted_rad_s)
        return request,receipt,self.wheel

    def emergency_stop(self, reason):
        self.stopped = True
        self.stop_reason = reason
        self.wheel = Wheel(self.wheel.ms,self.wheel.angles,self.kinematics.inverse(ZERO))

@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    capture_ns: int
    received_ns: int
    utc: str | None
    original_name: str
    timestamp_kind: str

def images_in(path: Path):
    paths = sorted(p for p in path.iterdir() if p.suffix.lower() in {".png",".jpg",".jpeg",".bmp"})
    if not paths:
        raise ValueError("图像目录为空")
    for file in paths:
        start = perf_counter_ns()
        with Image.open(file) as image:
            rgb = np.asarray(image.convert("RGB"))
        yield Frame(rgb,start,perf_counter_ns(),None,file.name,"file_decode")

def camera_frames(index, count, backend):
    api = {"msmf":cv2.CAP_MSMF,"dshow":cv2.CAP_DSHOW}[backend]
    device = cv2.VideoCapture(index,api)
    try:
        if not device.isOpened():
            raise Blocked(f"CAMERA_NOT_FOUND: {backend}/{index}")
        device.set(cv2.CAP_PROP_FRAME_WIDTH,320)
        device.set(cv2.CAP_PROP_FRAME_HEIGHT,240)
        for n in range(count):
            requested = perf_counter_ns()
            ok,bgr = device.read()
            returned = perf_counter_ns()
            acquired = datetime.now(timezone.utc).isoformat()
            if not ok or bgr is None:
                raise Blocked("CAMERA_FRAME_UNAVAILABLE")
            if bgr.shape!=(240,320,3):
                raise Blocked(f"CAMERA_MODE_UNSUPPORTED: {bgr.shape}")
            yield Frame(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),requested,returned,acquired,
                        f"uvc_{n:05d}","host_read_bounds")
    finally:
        device.release()

