"""机器人关节极限与预测越限检测算法。

算法同时检查位置软/硬限位、速度/加速度/力矩限制、短时状态外推和制动距离。
连续旋转关节不检查位置上下界，但仍检查速度、加速度和力矩。所有物理限制均由
机器人配置提供；未提供制动能力时不会猜测机器人能否及时停车。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np


SEVERITY_LABELS = ("normal", "warning", "serious", "critical")


def _matrix(values: Sequence[Sequence[float]] | np.ndarray, name: str) -> np.ndarray:
    """将关节时序信号规范为二维有限浮点矩阵。"""
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] == 0:
        raise ValueError(f"{name} 必须是形状为 [采样数, 关节数] 的二维矩阵")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} 包含 NaN 或 Inf")
    return result


def _timestamps(values: Sequence[int] | np.ndarray, sample_count: int) -> np.ndarray:
    """校验严格递增的整数纳秒时间戳。"""
    result = np.asarray(values)
    if result.ndim != 1 or len(result) != sample_count:
        raise ValueError("timestamps_ns 必须是一维数组，且长度与 joint_positions 相同")
    if not np.issubdtype(result.dtype, np.integer):
        raise ValueError("timestamps_ns 必须使用整数纳秒")
    result = result.astype(np.int64, copy=False)
    if np.any(result < 0) or (len(result) > 1 and np.any(np.diff(result) <= 0)):
        raise ValueError("timestamps_ns 必须非负且严格递增")
    return result


def _vector(
    values: float | Sequence[float] | np.ndarray | None,
    width: int,
    name: str,
    *,
    positive: bool,
    allow_infinite: bool = False,
) -> np.ndarray | None:
    """展开标量或逐关节参数，并按参数语义校验取值范围。"""
    if values is None:
        return None
    result = np.asarray(values, dtype=np.float64)
    if result.ndim == 0:
        result = np.full(width, float(result), dtype=np.float64)
    finite_ok = not np.any(np.isnan(result)) if allow_infinite else np.all(np.isfinite(result))
    if result.shape != (width,) or not finite_ok or (positive and np.any(result <= 0)):
        qualifier = "非 NaN" if allow_infinite else "有限"
        sign = "正" if positive else ""
        raise ValueError(f"{name} 必须是{sign}{qualifier}标量或长度为 {width} 的向量")
    return result


def _derive(values: np.ndarray, timestamps_ns: np.ndarray, first_valid_row: int) -> np.ndarray:
    """按实际 dt 计算后向差分，并保留与输入一致的行索引。"""
    result = np.full_like(values, np.nan, dtype=np.float64)
    if len(values) <= first_valid_row:
        return result
    start = first_valid_row
    dt_sec = (timestamps_ns[start:] - timestamps_ns[start - 1 : -1]).astype(np.float64) / 1e9
    result[start:] = (values[start:] - values[start - 1 : -1]) / dt_sec[:, None]
    return result


def _limit_level(ratio: float, warning_ratio: float, critical_ratio: float) -> int:
    """将运动学或力矩限制比值转换为统一严重度。"""
    if ratio >= critical_ratio:
        return 3
    if ratio >= 1.0:
        return 2
    if ratio >= warning_ratio:
        return 1
    return 0


def _serializable_metrics(metrics: dict[str, float]) -> dict[str, float]:
    """仅输出有限指标，避免报告产生非标准 JSON 的 NaN/Inf。"""
    return {name: float(value) for name, value in metrics.items() if np.isfinite(value)}


def detect_joint_limits(
    timestamps_ns: Sequence[int] | np.ndarray,
    joint_positions: Sequence[Sequence[float]] | np.ndarray,
    *,
    lower_limits: Sequence[float] | np.ndarray,
    upper_limits: Sequence[float] | np.ndarray,
    joint_names: Sequence[str] | None = None,
    continuous_indices: Iterable[int] = (),
    position_period: float = 2 * np.pi,
    joint_velocities: Sequence[Sequence[float]] | np.ndarray | None = None,
    joint_accelerations: Sequence[Sequence[float]] | np.ndarray | None = None,
    joint_torques: Sequence[Sequence[float]] | np.ndarray | None = None,
    velocity_limits: float | Sequence[float] | np.ndarray | None = None,
    acceleration_limits: float | Sequence[float] | np.ndarray | None = None,
    torque_limits: float | Sequence[float] | np.ndarray | None = None,
    soft_margins: float | Sequence[float] | np.ndarray | None = None,
    soft_margin_ratio: float = 0.05,
    braking_acceleration_limits: float | Sequence[float] | np.ndarray | None = None,
    prediction_horizon_sec: float = 0.25,
    warning_ratio: float = 0.8,
    critical_ratio: float = 1.2,
    reject_level: int = 2,
) -> dict[str, Any]:
    """检测逐关节位置、运动和力矩限制，并给出连续风险事件。

    Args:
        timestamps_ns: 与状态逐行对应的严格递增整数纳秒时间戳。
        joint_positions: ``[N, J]`` 关节位置矩阵。
        lower_limits/upper_limits: J 维位置上下限；非连续关节必须为有限值。
        joint_names: J 个稳定关节名称，省略时使用索引名称。
        continuous_indices: 无位置边界的连续旋转关节索引。
        position_period: 连续关节编码周期。
        joint_velocities/joint_accelerations: 可选实测信号；缺失时按真实 dt 差分。
        joint_torques: 可选实测或估计关节力矩。
        velocity_limits/acceleration_limits/torque_limits: 标量或 J 维正限制。
        soft_margins: 逐关节软限位宽度；省略时由位置范围和比例生成。
        soft_margin_ratio: 默认软限位占总范围比例，必须小于 0.5。
        braking_acceleration_limits: 用于 ``v²/(2a)`` 制动距离检查的最大减速度。
        prediction_horizon_sec: 常速度线性外推时域；零表示关闭预测越限。
        warning_ratio/critical_ratio: 动力学限制的预警和关键比值。
        reject_level: 报告拒绝门槛。

    Returns:
        包含信号来源、逐类阈值、整体等级和按关节合并事件的字典。

    Notes:
        连续关节只跳过位置上下限检查，速度、加速度和力矩限制仍然生效。未提供
        制动能力时不会猜测制动距离；未提供某类限制时也不会生成该类事件。
    """
    # 位置是所有检查的索引基准；先固定 N×J 形状，再校验时间与关节元数据。
    positions = _matrix(joint_positions, "joint_positions")
    timestamps = _timestamps(timestamps_ns, len(positions))
    width = positions.shape[1]

    names = list(joint_names) if joint_names is not None else [f"joint_{index}" for index in range(width)]
    if len(names) != width or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("joint_names 必须与关节维度等长且名称非空")
    continuous = tuple(continuous_indices)
    if len(set(continuous)) != len(continuous) or any(index < 0 or index >= width for index in continuous):
        raise ValueError("continuous_indices 包含重复值或越界索引")
    if not np.isfinite(position_period) or position_period <= 0:
        raise ValueError("position_period 必须是正有限数值")

    # 连续关节的编码角度可能从 +pi 跳到 -pi。先展开相位再推导速度，避免把正常
    # 回绕误判为极高速度；非连续关节保持原值，以便真实硬限位越界仍可被检测。
    positions = positions.copy()
    for index in continuous:
        positions[:, index] = np.unwrap(positions[:, index], period=position_period)

    lower = _vector(lower_limits, width, "lower_limits", positive=False, allow_infinite=True)
    upper = _vector(upper_limits, width, "upper_limits", positive=False, allow_infinite=True)
    assert lower is not None and upper is not None
    for index in range(width):
        if index not in continuous and (not np.isfinite(lower[index]) or not np.isfinite(upper[index])):
            raise ValueError(f"非连续关节 {names[index]} 必须配置有限位置上下限")
        if lower[index] >= upper[index]:
            raise ValueError(f"关节 {names[index]} 的 lower_limit 必须小于 upper_limit")

    if not 0 <= soft_margin_ratio < 0.5:
        raise ValueError("soft_margin_ratio 必须在 [0, 0.5) 内")
    if not np.isfinite(prediction_horizon_sec) or prediction_horizon_sec < 0:
        raise ValueError("prediction_horizon_sec 必须是非负有限数值")
    if not 0 < warning_ratio < 1 or critical_ratio <= 1:
        raise ValueError("warning_ratio 必须在 (0, 1)，critical_ratio 必须 > 1")
    if reject_level not in {1, 2, 3}:
        raise ValueError("reject_level 必须是 1、2 或 3")

    # 未提供的速度/加速度从位置后向差分；报告会明确记录来源，便于区分测量值和估计值。
    if joint_velocities is None:
        velocities = _derive(positions, timestamps, 1)
        velocity_source = "derived_from_position"
    else:
        velocities = _matrix(joint_velocities, "joint_velocities")
        velocity_source = "provided"
    if velocities.shape != positions.shape:
        raise ValueError("joint_velocities 的形状必须与 joint_positions 相同")

    if joint_accelerations is None:
        accelerations = _derive(velocities, timestamps, 2 if joint_velocities is None else 1)
        acceleration_source = "derived_from_velocity"
    else:
        accelerations = _matrix(joint_accelerations, "joint_accelerations")
        acceleration_source = "provided"
    if accelerations.shape != positions.shape:
        raise ValueError("joint_accelerations 的形状必须与 joint_positions 相同")

    torques = None if joint_torques is None else _matrix(joint_torques, "joint_torques")
    if torques is not None and torques.shape != positions.shape:
        raise ValueError("joint_torques 的形状必须与 joint_positions 相同")

    # 每类限制独立可选。None 代表该物理量不可判定，不使用机器人无关默认值。
    velocity_caps = _vector(velocity_limits, width, "velocity_limits", positive=True)
    acceleration_caps = _vector(acceleration_limits, width, "acceleration_limits", positive=True)
    torque_caps = _vector(torque_limits, width, "torque_limits", positive=True)
    braking_caps = _vector(
        braking_acceleration_limits,
        width,
        "braking_acceleration_limits",
        positive=True,
    )

    if soft_margins is None:
        # 默认软限位按关节行程比例生成；连续关节的位置软限位固定为 0 且不参与检测。
        margins = np.zeros(width, dtype=np.float64)
        for index in range(width):
            if index not in continuous:
                margins[index] = (upper[index] - lower[index]) * soft_margin_ratio
    else:
        margins = _vector(soft_margins, width, "soft_margins", positive=False)
        assert margins is not None
        if np.any(margins < 0):
            raise ValueError("soft_margins 不能为负数")
        for index in range(width):
            if index not in continuous and margins[index] * 2 >= upper[index] - lower[index]:
                raise ValueError(f"关节 {names[index]} 的 soft_margin 必须小于行程的一半")

    # levels/reasons/metrics 以原始采样索引组织，最后再合并为连续事件。
    levels = np.zeros((len(positions), width), dtype=np.int8)
    reasons: list[list[list[str]]] = [[[] for _ in range(width)] for _ in range(len(positions))]
    metrics: list[list[dict[str, float]]] = [[{} for _ in range(width)] for _ in range(len(positions))]

    for sample_index in range(len(positions)):
        for joint_index in range(width):
            q = positions[sample_index, joint_index]
            v = velocities[sample_index, joint_index]
            a = accelerations[sample_index, joint_index]
            sample_metrics = metrics[sample_index][joint_index]
            sample_metrics["position"] = q

            if joint_index not in continuous:
                distance_lower = q - lower[joint_index]
                distance_upper = upper[joint_index] - q
                sample_metrics.update(
                    {
                        "distance_to_lower": distance_lower,
                        "distance_to_upper": distance_upper,
                        "soft_margin": margins[joint_index],
                    }
                )
                if q < lower[joint_index] or q > upper[joint_index]:
                    levels[sample_index, joint_index] = 3
                    reasons[sample_index][joint_index].append("hard_position_limit")
                elif min(distance_lower, distance_upper) <= margins[joint_index]:
                    levels[sample_index, joint_index] = max(levels[sample_index, joint_index], 1)
                    reasons[sample_index][joint_index].append("soft_position_margin")

                # 短时外推用于提前发现即将越限，不把预测结果当作已经发生的硬越限。
                if prediction_horizon_sec > 0 and np.isfinite(v):
                    predicted = q + v * prediction_horizon_sec
                    if np.isfinite(a):
                        predicted += 0.5 * a * prediction_horizon_sec**2
                    sample_metrics["predicted_position"] = predicted
                    if predicted < lower[joint_index] or predicted > upper[joint_index]:
                        levels[sample_index, joint_index] = max(levels[sample_index, joint_index], 2)
                        reasons[sample_index][joint_index].append("predicted_position_limit")

                # 制动距离只沿当前运动方向比较；速度为零时不产生虚假的制动告警。
                if braking_caps is not None and np.isfinite(v) and v != 0:
                    stopping_distance = v * v / (2 * braking_caps[joint_index])
                    remaining = distance_upper if v > 0 else distance_lower
                    sample_metrics["stopping_distance"] = stopping_distance
                    sample_metrics["remaining_distance_in_motion_direction"] = remaining
                    if stopping_distance + margins[joint_index] >= remaining:
                        levels[sample_index, joint_index] = max(levels[sample_index, joint_index], 2)
                        reasons[sample_index][joint_index].append("insufficient_braking_distance")

            for signal_name, signal_value, caps in (
                ("velocity", v, velocity_caps),
                ("acceleration", a, acceleration_caps),
                ("torque", np.nan if torques is None else torques[sample_index, joint_index], torque_caps),
            ):
                if caps is None or not np.isfinite(signal_value):
                    continue
                ratio = abs(signal_value) / caps[joint_index]
                sample_metrics[f"{signal_name}_ratio"] = ratio
                level = _limit_level(ratio, warning_ratio, critical_ratio)
                if level:
                    levels[sample_index, joint_index] = max(levels[sample_index, joint_index], level)
                    reasons[sample_index][joint_index].append(f"{signal_name}_limit")

    events: list[dict[str, Any]] = []
    for joint_index in range(width):
        cursor = 0
        while cursor < len(positions):
            if levels[cursor, joint_index] == 0:
                cursor += 1
                continue
            start = cursor
            while cursor + 1 < len(positions) and levels[cursor + 1, joint_index] > 0:
                cursor += 1
            end = cursor
            run = levels[start : end + 1, joint_index]
            peak_offset = int(np.argmax(run))
            peak_index = start + peak_offset
            level = int(run[peak_offset])
            event_reasons = sorted(
                {reason for index in range(start, end + 1) for reason in reasons[index][joint_index]}
            )
            events.append(
                {
                    "type": "joint_limit",
                    "level": level,
                    "severity": SEVERITY_LABELS[level],
                    "joint_index": joint_index,
                    "joint_name": names[joint_index],
                    "start_index": start,
                    "end_index": end,
                    "peak_index": peak_index,
                    "start_time_ns": int(timestamps[start]),
                    "end_time_ns": int(timestamps[end]),
                    "peak_time_ns": int(timestamps[peak_index]),
                    "reasons": event_reasons,
                    "peak_metrics": _serializable_metrics(metrics[peak_index][joint_index]),
                }
            )
            cursor += 1

    events.sort(key=lambda event: (event["start_index"], -event["level"], event["joint_index"]))
    peak_level = max((event["level"] for event in events), default=0)
    return {
        "checkable": True,
        "valid": peak_level < reject_level,
        "severity_level": peak_level,
        "severity": SEVERITY_LABELS[peak_level],
        "sample_count": len(positions),
        "joint_names": names,
        "continuous_joint_names": [names[index] for index in continuous],
        "velocity_source": velocity_source,
        "acceleration_source": acceleration_source,
        "checks": {
            "position_limits": True,
            "velocity_limits": velocity_caps is not None,
            "acceleration_limits": acceleration_caps is not None,
            "torque_limits": torque_caps is not None and torques is not None,
            "prediction": prediction_horizon_sec > 0,
            "braking_distance": braking_caps is not None,
        },
        "thresholds": {
            "warning_ratio": warning_ratio,
            "serious_ratio": 1.0,
            "critical_ratio": critical_ratio,
            "prediction_horizon_sec": prediction_horizon_sec,
            "reject_level": reject_level,
        },
        "event_count": len(events),
        "events": events,
    }


__all__ = ["detect_joint_limits"]
