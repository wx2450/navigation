"""导航使用的零速命令及归档名义条件。"""
from dataclasses import dataclass

from .contracts import BodyVelocityCommand

ZERO = BodyVelocityCommand(v_x=0., v_y=0., yaw_rate=0.)

@dataclass(frozen=True)
class Condition:
    delay_ms: int

CONDITIONS = (Condition(0),)

