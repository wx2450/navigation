"""公开地图几何，单位 m/rad。"""
from dataclasses import dataclass
from math import pi

from .parking_odometry import Pose
from .resources import ROOT

DIRECTIONS = {"LEFT": ((0.,1.),pi/2), "STRAIGHT": ((1.,0.),0.), "RIGHT": ((0.,-1.),-pi/2)}
BAY_M = .325
SIGN_X_M = -.170

@dataclass(frozen=True)
class Station:
    position_m: tuple[float, float]
    yaw_rad: float

@dataclass(frozen=True)
class Gate:
    direction: str
    lane: str
    next_node: str | None = None

@dataclass(frozen=True)
class Node:
    name: str
    kind: str
    frame: Station
    gates: tuple[Gate, ...]

