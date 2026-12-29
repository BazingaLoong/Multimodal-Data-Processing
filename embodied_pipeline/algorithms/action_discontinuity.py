"""机器人动作突变检测算法。

本模块只依赖 NumPy，可直接用于从 ROS2/MCAP 解码后的动作矩阵。算法不会修改
输入轨迹，也不会把离线质检结果冒充实时安全控制结论。

动作突变由四类可配置指标共同描述：原始动作步长、一阶变化率、二阶变化率和
三阶变化率。对于位置指令，这四项通常分别对应位置跳变、速度、加速度和 jerk；
对于速度或力矩指令，它们仍是数学导数，但物理名称应由调用方结合 action_mode
解释。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np


SEVERITY_LABELS = ("normal", "warning", "serious", "critical")


def _as_signal_matrix(values: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """把动作数据转换为二维有限浮点矩阵，并拒绝不完整样本。"""
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise ValueError("actions 必须是形状为 [采样数, 动作维度] 的二维矩阵")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("actions 包含 NaN 或 Inf")
    return matrix


def _as_timestamps(timestamps_ns: Sequence[int] | np.ndarray, sample_count: int) -> np.ndarray:
    """校验纳秒时间戳，确保差分计算不会掩盖回退或重复时间。"""
    timestamps = np.asarray(timestamps_ns)
    if timestamps.ndim != 1 or len(timestamps) != sample_count:
        raise ValueError("timestamps_ns 必须是一维数组，且长度与 actions 相同")
    if not np.issubdtype(timestamps.dtype, np.integer):
        raise ValueError("timestamps_ns 必须使用整数纳秒")
    timestamps = timestamps.astype(np.int64, copy=False)
    if np.any(timestamps < 0):
        raise ValueError("timestamps_ns 不能为负数")
    if len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0):
        raise ValueError("timestamps_ns 必须严格递增；请先完成时间戳有效性检测")
    return timestamps


def _expand_positive_limits(
    values: float | Sequence[float] | np.ndarray | None,
    width: int,
    name: str,
) -> np.ndarray | None:
    """把标量或逐维限制展开为向量；未配置的指标返回 None 并跳过。"""
    if values is None:
        return None
    limits = np.asarray(values, dtype=np.float64)
    if limits.ndim == 0:
        limits = np.full(width, float(limits), dtype=np.float64)
    if limits.shape != (width,) or not np.all(np.isfinite(limits)) or np.any(limits <= 0):
        raise ValueError(f"{name} 必须是正有限标量或长度为 {width} 的正有限向量")
    return limits


def _backward_derivative(values: np.ndarray, timestamps_ns: np.ndarray, first_valid_row: int) -> np.ndarray:
    """按真实相邻采样间隔计算后向差分，并用 NaN 标记不可计算的前导行。"""
    derivative = np.full_like(values, np.nan, dtype=np.float64)
    if len(values) <= first_valid_row:
        return derivative

    # 对第 k 阶导数，仅从两端都已具备第 k-1 阶导数的行开始计算。
    start = first_valid_row
    dt_sec = (timestamps_ns[start:] - timestamps_ns[start - 1 : -1]).astype(np.float64) / 1e9
    derivative[start:] = (values[start:] - values[start - 1 : -1]) / dt_sec[:, None]
    return derivative


def _ratio_to_level(ratio: float, warning_ratio: float, critical_ratio: float) -> int:
    """把无量纲限制比值转换为统一四级严重度。"""
    if ratio >= critical_ratio:
        return 3
    if ratio >= 1.0:
        return 2
    if ratio >= warning_ratio:
        return 1
    return 0


def _build_events(
    metric_name: str,
    ratios: np.ndarray,
    values: np.ndarray,
    limits: np.ndarray,
    timestamps_ns: np.ndarray,
    channel_names: Sequence[str],
    warning_ratio: float,
    critical_ratio: float,
    min_consecutive_samples: int,
) -> list[dict[str, Any]]:
    """把逐采样命中合并为逐动作维度事件，并保留峰值证据。"""
    events: list[dict[str, Any]] = []
    sample_count, width = ratios.shape

    for channel_index in range(width):
        active = np.isfinite(ratios[:, channel_index]) & (ratios[:, channel_index] >= warning_ratio)
        cursor = 0
        while cursor < sample_count:
            if not active[cursor]:
                cursor += 1
                continue

            start = cursor
            while cursor + 1 < sample_count and active[cursor + 1]:
                cursor += 1
            end = cursor

            run_ratios = ratios[start : end + 1, channel_index]
            peak_offset = int(np.nanargmax(run_ratios))
            peak_index = start + peak_offset
            peak_ratio = float(run_ratios[peak_offset])
            level = _ratio_to_level(peak_ratio, warning_ratio, critical_ratio)

            # 去抖只过滤短暂的一级预警；真正越限或关键突变必须立即保留。
            if level > 1 or end - start + 1 >= min_consecutive_samples:
                events.append(
                    {
                        "type": "action_discontinuity",
                        "metric": metric_name,
                        "level": level,
                        "severity": SEVERITY_LABELS[level],
                        "channel_index": channel_index,
                        "channel_name": channel_names[channel_index],
                        "start_index": start,
                        "end_index": end,
                        "peak_index": peak_index,
                        "start_time_ns": int(timestamps_ns[start]),
                        "end_time_ns": int(timestamps_ns[end]),
                        "peak_time_ns": int(timestamps_ns[peak_index]),
                        "peak_absolute_value": float(abs(values[peak_index, channel_index])),
                        "configured_limit": float(limits[channel_index]),
                        "peak_ratio": peak_ratio,
                    }
                )
            cursor += 1
    return events


def detect_action_discontinuities(
    timestamps_ns: Sequence[int] | np.ndarray,
    actions: Sequence[Sequence[float]] | np.ndarray,
    *,
    channel_names: Sequence[str] | None = None,
    action_mode: str = "position",
    continuous_indices: Iterable[int] = (),
    position_period: float = 2 * np.pi,
    step_limits: float | Sequence[float] | np.ndarray | None = None,
    first_derivative_limits: float | Sequence[float] | np.ndarray | None = None,
    second_derivative_limits: float | Sequence[float] | np.ndarray | None = None,
    third_derivative_limits: float | Sequence[float] | np.ndarray | None = None,
    warning_ratio: float = 0.8,
    critical_ratio: float = 1.5,
    min_consecutive_samples: int = 2,
    reject_level: int = 2,
) -> dict[str, Any]:
    """检测动作步长及前三阶导数突变，返回 JSON 可序列化报告。

    Args:
        timestamps_ns: 与动作逐行对应的严格递增整数纳秒时间戳。
        actions: ``[N, D]`` 动作矩阵，不允许 NaN/Inf。
        channel_names: D 个动作通道名称；省略时生成 ``action_0...``。
        action_mode: ``position``、``velocity``、``torque`` 或 ``generic``。该字段
            描述导数的物理含义；只有 ``position`` 会对连续通道展开相位。
        continuous_indices: 周期位置通道索引，仅在位置模式中应用。
        position_period: 连续通道周期，弧度编码通常使用 ``2*pi``。
        step_limits: 单采样绝对步长限制。
        first_derivative_limits: 一阶变化率限制。
        second_derivative_limits: 二阶变化率限制。
        third_derivative_limits: 三阶变化率限制。
        warning_ratio: 限制比值达到该值时产生一级预警，必须位于 ``(0, 1)``。
        critical_ratio: 限制比值达到该值时产生三级事件，必须大于 1。
        min_consecutive_samples: 一级预警最少连续样本数；二、三级事件不去抖。
        reject_level: ``valid=False`` 的最低事件等级。

    Returns:
        包含整体等级、逐指标峰值、逐采样最大比值和事件列表的字典。事件索引
        与原始输入行完全一致，便于上层生成裁剪区间。

    Raises:
        ValueError: 输入形状、时间戳、名称、索引或阈值不满足契约。

    Notes:
        各限制可配置为标量或 D 维向量。未配置限制的指标仍会被计算，以保持
        导数链一致，但不会参与分级。``reject_level`` 只改变报告结论，不修改样本。
    """
    # 先规范输入再读取维度，保证后续广播、索引与事件位置都基于同一契约。
    matrix = _as_signal_matrix(actions)
    timestamps = _as_timestamps(timestamps_ns, len(matrix))
    width = matrix.shape[1]

    if action_mode not in {"position", "velocity", "torque", "generic"}:
        raise ValueError("action_mode 必须是 position、velocity、torque 或 generic")
    if not 0 < warning_ratio < 1 or critical_ratio <= 1:
        raise ValueError("warning_ratio 必须在 (0, 1)，critical_ratio 必须 > 1")
    if min_consecutive_samples < 1:
        raise ValueError("min_consecutive_samples 必须 >= 1")
    if reject_level not in {1, 2, 3}:
        raise ValueError("reject_level 必须是 1、2 或 3")
    if not np.isfinite(position_period) or position_period <= 0:
        raise ValueError("position_period 必须是正有限数值")

    names = list(channel_names) if channel_names is not None else [f"action_{index}" for index in range(width)]
    if len(names) != width or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("channel_names 必须与动作维度等长且名称非空")

    # 只有位置型动作需要处理角度回绕。连续关节索引重复或越界都属于配置错误。
    continuous = tuple(continuous_indices)
    if len(set(continuous)) != len(continuous) or any(index < 0 or index >= width for index in continuous):
        raise ValueError("continuous_indices 包含重复值或越界索引")
    normalized = matrix.copy()
    if action_mode == "position":
        for index in continuous:
            normalized[:, index] = np.unwrap(normalized[:, index], period=position_period)

    # 每阶导数都保留与输入相同的行数，便于事件索引直接回查原始消息。
    step = np.full_like(normalized, np.nan)
    if len(normalized) > 1:
        step[1:] = normalized[1:] - normalized[:-1]
    first = _backward_derivative(normalized, timestamps, 1)
    second = _backward_derivative(first, timestamps, 2)
    third = _backward_derivative(second, timestamps, 3)

    # 每项保存“限制向量 + 对应物理量矩阵”。None 限制表示保留计算但关闭检测，
    # 避免用任意默认阈值替用户做机器人相关的安全决策。
    configured = {
        "step": (_expand_positive_limits(step_limits, width, "step_limits"), step),
        "first_derivative": (
            _expand_positive_limits(first_derivative_limits, width, "first_derivative_limits"),
            first,
        ),
        "second_derivative": (
            _expand_positive_limits(second_derivative_limits, width, "second_derivative_limits"),
            second,
        ),
        "third_derivative": (
            _expand_positive_limits(third_derivative_limits, width, "third_derivative_limits"),
            third,
        ),
    }

    events: list[dict[str, Any]] = []
    peak_ratios: dict[str, float | None] = {}
    # 逐采样峰值比值可直接作为碰撞算子的辅助证据；不可计算的前导导数按 0 处理。
    sample_peak_ratios = np.zeros(len(matrix), dtype=np.float64)
    for metric_name, (limits, metric_values) in configured.items():
        if limits is None:
            peak_ratios[metric_name] = None
            continue
        ratios = np.abs(metric_values) / limits[None, :]
        finite_or_zero = np.where(np.isfinite(ratios), ratios, 0.0)
        sample_peak_ratios = np.maximum(sample_peak_ratios, np.max(finite_or_zero, axis=1))
        finite_ratios = ratios[np.isfinite(ratios)]
        peak_ratios[metric_name] = float(np.max(finite_ratios)) if finite_ratios.size else 0.0
        events.extend(
            _build_events(
                metric_name,
                ratios,
                metric_values,
                limits,
                timestamps,
                names,
                warning_ratio,
                critical_ratio,
                min_consecutive_samples,
            )
        )

    # 稳定排序先按时间，再把同一时刻更严重事件放前，最后按通道固定顺序。
    events.sort(key=lambda event: (event["start_index"], -event["level"], event["channel_index"]))
    peak_level = max((event["level"] for event in events), default=0)
    available_metrics = [name for name, (limits, _) in configured.items() if limits is not None]
    # checkable 与 valid 分开：完全未配置限制时没有事件，但不能据此声称动作正常。
    return {
        "checkable": bool(available_metrics),
        "valid": peak_level < reject_level,
        "severity_level": peak_level,
        "severity": SEVERITY_LABELS[peak_level],
        "action_mode": action_mode,
        "sample_count": len(matrix),
        "channel_names": names,
        "available_metrics": available_metrics,
        "peak_ratios": peak_ratios,
        "sample_peak_ratios": sample_peak_ratios.tolist(),
        "thresholds": {
            "warning_ratio": warning_ratio,
            "serious_ratio": 1.0,
            "critical_ratio": critical_ratio,
            "min_consecutive_samples": min_consecutive_samples,
            "reject_level": reject_level,
        },
        "event_count": len(events),
        "events": events,
    }


__all__ = ["detect_action_discontinuities"]
