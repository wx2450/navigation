"""基于独立量测的 canonical-X 运动学拟合。"""
import numpy as np

from navigation.contracts import BodyVelocityCommand
from navigation.plant import ZERO

BASIS = np.array([[1,1,1,1],[-1,1,1,-1],[-1,1,-1,1]],dtype=float)/4

def calibrate(data):
    ticks = np.asarray(data["ticks_per_wheel_rev"],dtype=float)
    signs = np.asarray(data["encoder_signs"])
    if ticks.shape!=(4,) or not np.isfinite(ticks).all() or not (ticks>0).all():
        raise ValueError("需要四轮每轮一圈计数")
    if signs.shape!=(4,) or not np.isin(signs,[-1,1]).all():
        raise ValueError("需要 FL FR RL RR 四轮实测编码器符号")
    samples = data["samples"]
    counts = np.asarray([r["delta_counts"] for r in samples],dtype=float)
    displacement = np.asarray([r["reference_body_delta_m_rad"] for r in samples],dtype=float)
    if (counts.ndim!=2 or counts.shape[1]!=4 or displacement.shape!=(len(counts),3)
            or not np.isfinite(counts).all() or not np.isfinite(displacement).all()):
        raise ValueError("计数与外部位移样本无效")
    motion = (counts * (2*np.pi*signs/ticks)) @ BASIS.T
    if np.linalg.matrix_rank(motion)!=3 or not ((motion.min(axis=0)<0)&(motion.max(axis=0)>0)).all():
        raise ValueError("需要独立的前后、左右和双向旋转样本")
    linear, measured = motion[:,:2].ravel(), displacement[:,:2].ravel()
    radius = (linear @ measured) / (linear @ linear)
    yaw = motion[:,2]
    gain = (yaw @ displacement[:,2]) / (yaw @ yaw)
    if min(radius,gain)<=0:
        raise ValueError("拟合符号冲突，请核对轮序/方向")
    estimate = motion * [radius,radius,gain]
    return {"effective_radius_m":float(radius),"effective_half_span_sum_m":float(radius/gain),
            "rmse_body_m_rad":np.sqrt(np.mean((estimate-displacement)**2,axis=0)).tolist(),
            "reference":data,"status":"FIT_REQUIRES_REVIEW"}

def bench_plan():
    # 合成命令，用于验证模拟端生命周期和收据结构。
    return [BodyVelocityCommand(v_x=.02,v_y=0.,yaw_rate=0.)]*10 + [ZERO]*26

