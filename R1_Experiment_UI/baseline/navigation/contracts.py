"""P0 的命令、反馈和观测契约；不包含环境步进或渲染。"""

from typing import Annotated, Literal

import numpy as np
from pydantic import (
    BaseModel, BeforeValidator, ConfigDict, Field, TypeAdapter,
    field_serializer, field_validator,
)


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False,
        arbitrary_types_allowed=True, revalidate_instances="always",
    )


def _sequence(value: object) -> object:
    # YAML/JSON 的序列在边界转成不可变 tuple，不转换字符串或数值类型。
    if isinstance(value, (list, tuple)):
        return tuple(value)
    if isinstance(value, np.ndarray) and value.ndim == 1:
        return tuple(value.tolist())
    return value


Finite = Annotated[float, Field(allow_inf_nan=False)]
Positive = Annotated[Finite, Field(gt=0)]
NonNegative = Annotated[Finite, Field(ge=0)]
WheelVector = Annotated[tuple[Finite, Finite, Finite, Finite], BeforeValidator(_sequence)]
Vector2 = Annotated[tuple[Finite, Finite], BeforeValidator(_sequence)]
Vector3 = Annotated[tuple[Finite, Finite, Finite], BeforeValidator(_sequence)]

def _signs(value: object) -> object:
    items = _sequence(value)
    if isinstance(items, tuple) and any(type(x) is not int or x not in (-1, 1) for x in items):
        raise ValueError("符号必须为整数 +1 或 -1，不接受 bool/浮点代替")
    return items


SignVector = Annotated[
    tuple[Literal[-1, 1], Literal[-1, 1], Literal[-1, 1], Literal[-1, 1]],
    BeforeValidator(_signs),
]
WHEEL_ORDER = ("front_left", "front_right", "rear_left", "rear_right")


class BodyVelocityCommand(StrictModel):
    """B 系 X 前/Y 左，单位 m/s、m/s、rad/s；正 yaw 逆时针。"""

    kind: Literal["body_velocity"] = "body_velocity"
    v_x: Finite
    v_y: Finite
    yaw_rate: Finite


class WheelSpeedCommand(StrictModel):
    """规范 FL/FR/RL/RR 轮序，rad/s，纯前进时为正。"""

    kind: Literal["wheel_speed"] = "wheel_speed"
    wheel_speeds_rad_s: WheelVector


Action = Annotated[BodyVelocityCommand | WheelSpeedCommand, Field(discriminator="kind")]
_ACTION_ADAPTER = TypeAdapter(Action)


def parse_action(value: object) -> BodyVelocityCommand | WheelSpeedCommand:
    """拒绝两类混合输入、错误长度、额外字段和非有限数，不推进任何状态。"""
    return _ACTION_ADAPTER.validate_python(value)


class ControlReceipt(StrictModel):
    raw_wheel_speeds_rad_s: WheelVector
    applied_wheel_speeds_rad_s: WheelVector
    scale: Annotated[Finite, Field(ge=0, le=1)]
    exceeded_channels: tuple[str, ...]
    wheel_consistency_residual_rad_s: WheelVector


class WheelFeedback(StrictModel):
    wheel_speeds_rad_s: WheelVector
    sim_time_s: NonNegative
    source: Literal["ideal_simulated"] = "ideal_simulated"


class SensorObservation(StrictModel):
    """传感白名单。诊断对象不能通过此模型的额外字段进入策略输入。"""

    rgb: np.ndarray
    wheel_speeds_rad_s: WheelVector
    sim_time_s: NonNegative

    @field_validator("rgb")
    @classmethod
    def validate_rgb(cls, value: np.ndarray) -> np.ndarray:
        if value.dtype != np.uint8 or value.ndim != 3 or value.shape[2] != 3:
            raise ValueError("rgb 必须为 uint8 的 (height,width,3) RGB 数组")
        if value.shape[0] <= 0 or value.shape[1] <= 0:
            raise ValueError("rgb 宽高必须为正")
        # bytes 后备的只读副本，外部原数组的修改不能改变已发布观测。
        return np.frombuffer(value.tobytes(), dtype=np.uint8).reshape(value.shape)

    @field_serializer("rgb")
    def serialize_rgb(self, value: np.ndarray) -> list:
        return value.tolist()


class Diagnostics(StrictModel):
    """独立调试数据，禁止将此对象作为普通 observation 或策略输入。"""

    mode: Literal["kinematic_prototype"] = "kinematic_prototype"
    calibrated: Literal[False] = False
    control_receipt: ControlReceipt | None = None
    body_pose_world: Vector3 | None = None
    scene_id: str | None = None
    configuration_hash: str | None = None


class ResetResult(StrictModel):
    observation: SensorObservation
    diagnostics: Diagnostics


class StepResult(ResetResult):
    step_index: Annotated[int, Field(ge=1)]
