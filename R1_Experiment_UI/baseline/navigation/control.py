"""对称 45° canonical_x 理想麦克纳姆轮模型；不推进车体位姿。"""

import math

import numpy as np
from pydantic import model_validator

from .contracts import (
    BodyVelocityCommand, ControlReceipt, Positive, SignVector,
    StrictModel, WheelFeedback, WheelSpeedCommand, WheelVector, WHEEL_ORDER,
)


def rpm_to_rad_s(rpm: float) -> float:
    value = _finite_scalar(rpm, "rpm") * (2 * math.pi / 60)
    return _finite_scalar(value, "rad_s")


def rad_s_to_rpm(rad_s: float) -> float:
    value = _finite_scalar(rad_s, "rad_s") * (60 / (2 * math.pi))
    return _finite_scalar(value, "rpm")


def _finite_scalar(value: float, field: str) -> float:
    # 不把 bool、数字字符串或 NaN/Inf 当作有效物理量。
    if isinstance(value, (bool, str)) or not isinstance(value, (int, float, np.floating, np.integer)) or not math.isfinite(value):
        raise ValueError(f"{field}: 必须为有限数")
    return float(value)


def _wheels(value: object) -> tuple[float, float, float, float]:
    return WheelSpeedCommand(wheel_speeds_rad_s=value).wheel_speeds_rad_s


class MecanumKinematics(StrictModel):
    wheel_radius_m: Positive
    wheelbase_m: Positive
    track_width_m: Positive
    layout: str
    roller_angle_rad: Positive

    @model_validator(mode="after")
    def validate_layout(self) -> "MecanumKinematics":
        if self.layout != "canonical_x" or self.roller_angle_rad != math.pi / 4:
            raise ValueError("layout/roller_angle_rad: 仅支持 canonical_x、45°、对称等轮径模型")
        k = (self.wheelbase_m + self.track_width_m) / 2
        if not math.isfinite(k) or k <= 0:
            raise ValueError("wheelbase_m/track_width_m: 旋转系数必须为有限正数")
        return self

    @property
    def inverse_matrix(self) -> np.ndarray:
        """w=A v，轮角速度 rad/s；k=L/2+T/2，B 中 X 前/Y 左。"""
        k = (self.wheelbase_m + self.track_width_m) / 2
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return np.array([[1, -1, -k], [1, 1, k], [1, 1, -k], [1, -1, k]], dtype=float) / self.wheel_radius_m

    @property
    def forward_matrix(self) -> np.ndarray:
        """对称布局的解析 Moore–Penrose 逆 A+，与 D04 的三式一致。"""
        k = (self.wheelbase_m + self.track_width_m) / 2
        return self.wheel_radius_m / 4 * np.array(
            [[1, 1, 1, 1], [-1, 1, 1, -1], [-1 / k, 1 / k, -1 / k, 1 / k]],
            dtype=float,
        )

    def inverse(self, velocity: BodyVelocityCommand) -> tuple[float, float, float, float]:
        if not isinstance(velocity, BodyVelocityCommand):
            raise ValueError("velocity: 必须为 BodyVelocityCommand")
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                result = self.inverse_matrix @ np.array([velocity.v_x, velocity.v_y, velocity.yaw_rate])
            return _wheels(result)
        except FloatingPointError as exc:
            raise ValueError("velocity: 运动学数值超出有限浮点范围") from exc

    def forward(self, wheel_speeds: object) -> BodyVelocityCommand:
        wheels = _wheels(wheel_speeds)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                vx, vy, omega = self.forward_matrix @ np.asarray(wheels)
            return BodyVelocityCommand(v_x=float(vx), v_y=float(vy), yaw_rate=float(omega))
        except FloatingPointError as exc:
            raise ValueError("wheel_speeds: 运动学数值超出有限浮点范围") from exc

    def residual(self, wheel_speeds: object) -> tuple[float, float, float, float]:
        wheels = _wheels(wheel_speeds)
        projected = self.inverse(self.forward(wheels))
        return _wheels(np.asarray(wheels) - np.asarray(projected))


class WheelSignAdapter(StrictModel):
    """只做规范值/后端符号转换，不能替代其他滚子布局的运动学。"""

    joint_signs: SignVector
    encoder_signs: SignVector

    def to_joint(self, canonical: object) -> tuple[float, float, float, float]:
        return _wheels(np.asarray(_wheels(canonical)) * self.joint_signs)

    def from_joint(self, joint: object) -> tuple[float, float, float, float]:
        return self.to_joint(joint)  # ±1 的逆仍为其自身

    def to_encoder(self, canonical: object) -> tuple[float, float, float, float]:
        return _wheels(np.asarray(_wheels(canonical)) * self.encoder_signs)

    def from_encoder(self, encoder: object) -> tuple[float, float, float, float]:
        return self.to_encoder(encoder)


def limit_wheel_speeds(wheel_speeds: object, limits: object, kinematics: MecanumKinematics) -> ControlReceipt:
    """统一比例缩放，支持非等上限；残差描述数学不一致性，不是滑移。"""
    raw, maximum = _wheels(wheel_speeds), _wheels(limits)
    if any(limit <= 0 for limit in maximum):
        raise ValueError("limits: 每轮上限必须为正")
    scale = min([1.0] + [limit / abs(speed) for speed, limit in zip(raw, maximum) if speed != 0])
    applied = _wheels(tuple(speed * scale for speed in raw))
    return ControlReceipt(
        raw_wheel_speeds_rad_s=raw, applied_wheel_speeds_rad_s=applied,
        scale=scale, exceeded_channels=tuple(name for name, speed, limit in zip(WHEEL_ORDER, raw, maximum) if abs(speed) > limit),
        wheel_consistency_residual_rad_s=kinematics.residual(applied),
    )


class IdealWheelController:
    """setter 仅改下一子步目标；外部唯一时钟通过 advance_substep 发布状态。

    不推进位姿/轮角、不提供环境 step/reset、没有 PID/延迟/噪声/滑移。
    未来非理想修正可以接在目标与应用状态之间，当前只做限幅和理想跟随。
    """

    def __init__(self, kinematics: MecanumKinematics, limits: object, signs: WheelSignAdapter):
        self.kinematics = kinematics
        self.limits = _wheels(limits)
        self.signs = signs
        self._target = limit_wheel_speeds((0.0, 0.0, 0.0, 0.0), self.limits, kinematics)
        self._feedback = WheelFeedback(wheel_speeds_rad_s=(0.0, 0.0, 0.0, 0.0), sim_time_s=0.0)

    @property
    def target_receipt(self) -> ControlReceipt:
        return self._target

    def set_wheel_target_speeds(self, w_fl: float, w_fr: float, w_rl: float, w_rr: float) -> ControlReceipt:
        receipt = limit_wheel_speeds((w_fl, w_fr, w_rl, w_rr), self.limits, self.kinematics)
        self._target = receipt  # 所有校验通过后才原子替换，不影响上一采样反馈
        return receipt

    def set_body_target_velocity(self, v_x: float, v_y: float, yaw_rate: float) -> ControlReceipt:
        wheels = self.kinematics.inverse(BodyVelocityCommand(v_x=v_x, v_y=v_y, yaw_rate=yaw_rate))
        return self.set_wheel_target_speeds(*wheels)

    def get_joint_target_speeds(self) -> tuple[float, float, float, float]:
        return self.signs.to_joint(self._target.applied_wheel_speeds_rad_s)

    def advance_substep(self, sample_time_s: float) -> WheelFeedback:
        sample_time = _finite_scalar(sample_time_s, "sample_time_s")
        if sample_time <= self._feedback.sim_time_s:
            raise ValueError("sample_time_s: 必须晚于上一已完成子步")
        # 理想编码器生成与解码均有明确符号边界，不模拟虚构的计数精度。
        encoded = self.signs.to_encoder(self._target.applied_wheel_speeds_rad_s)
        feedback = WheelFeedback(wheel_speeds_rad_s=self.signs.from_encoder(encoded), sim_time_s=sample_time)
        self._feedback = feedback
        return feedback

    def get_wheel_speeds(self) -> tuple[float, float, float, float]:
        return self._feedback.wheel_speeds_rad_s

    def get_feedback(self) -> WheelFeedback:
        return self._feedback
