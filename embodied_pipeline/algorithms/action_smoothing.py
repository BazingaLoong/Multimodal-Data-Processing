"""有效连续片段内的因果 EMA 动作平滑算法。

默认只平滑连续动作维度，夹爪开关等离散维度保持原值。片段边界会重置 EMA，
避免跨越碰撞、丢帧或裁减区间传播历史状态。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np


def _expand_vector(
    values: float | Sequence[float] | np.ndarray | None,
    width: int,
    name: str,
) -> np.ndarray | None:
    """将可选标量或逐动作维度参数展开为有限向量。"""
    if values is None:
        return None
    result = np.asarray(values, dtype=np.float64)
    if result.ndim == 0:
        result = np.full(width, float(result), dtype=np.float64)
    if result.shape != (width,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} 必须是有限标量或长度为 {width} 的有限向量")
    return result


def smooth_actions_ema(
    actions: Sequence[Sequence[float]] | np.ndarray,
    *,
    alpha: float = 0.3,
    segment_ids: Sequence[int] | np.ndarray | None = None,
    continuous_indices: Iterable[int] = (),
    discrete_indices: Iterable[int] = (),
    position_period: float = 2 * np.pi,
    max_deviation: float | Sequence[float] | np.ndarray | None = None,
    lower_limits: float | Sequence[float] | np.ndarray | None = None,
    upper_limits: float | Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """对动作执行因果指数移动平均，并报告偏移和限位检查结果。

    Args:
        actions: ``[N, D]`` 有限动作矩阵。
        alpha: 当前样本权重，满足 ``0 < alpha <= 1``。1 表示不平滑。
        segment_ids: N 维整数片段 ID；负数表示无效样本，保留原值。
        continuous_indices: 需要先按周期展开、平滑后再保留连续表示的通道。
        discrete_indices: 夹爪开关、模式位等必须逐值保留的通道。
        position_period: 连续角编码周期。
        max_deviation: 平滑动作相对展开后原动作允许的最大逐通道偏离。
        lower_limits/upper_limits: 可选最终动作边界，必须成对提供。

    Returns:
        平滑动作、实际发生变化的采样掩码、最大偏离和两类越限掩码。函数不修改
        输入矩阵，``valid`` 只汇总偏离与限位检查。

    Notes:
        ``segment_ids`` 相同且相邻的样本属于一个有效片段；相同 ID 被无效样本或
        其他 ID 隔开时仍视为两个片段。EMA 在每段首样本重置，禁止跨裁剪区泄漏。
    """
    # 转为副本友好的 float64 视图；后续 working/smoothed 都显式 copy，不改输入。
    source = np.asarray(actions, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] == 0:
        raise ValueError("actions 必须是形状为 [采样数, 动作维度] 的二维矩阵")
    if not np.all(np.isfinite(source)):
        raise ValueError("actions 包含 NaN 或 Inf")
    if not np.isfinite(alpha) or not 0 < alpha <= 1:
        raise ValueError("alpha 必须在 (0, 1] 内")
    if not np.isfinite(position_period) or position_period <= 0:
        raise ValueError("position_period 必须是正有限数值")

    sample_count, width = source.shape
    # 没有片段标识时把所有样本视为一个连续段；空输入也得到长度为零的合法数组。
    if segment_ids is None:
        segments = np.zeros(sample_count, dtype=np.int64)
    else:
        segments = np.asarray(segment_ids)
        if segments.shape != (sample_count,) or not np.issubdtype(segments.dtype, np.integer):
            raise ValueError("segment_ids 必须是与 actions 等长的一维整数数组")
        segments = segments.astype(np.int64, copy=False)

    continuous = tuple(continuous_indices)
    discrete = tuple(discrete_indices)
    for name, indices in (("continuous_indices", continuous), ("discrete_indices", discrete)):
        if len(set(indices)) != len(indices) or any(index < 0 or index >= width for index in indices):
            raise ValueError(f"{name} 包含重复值或越界索引")
    if set(continuous) & set(discrete):
        raise ValueError("连续关节维度与离散动作维度不能重叠")

    deviation_caps = _expand_vector(max_deviation, width, "max_deviation")
    if deviation_caps is not None and np.any(deviation_caps <= 0):
        raise ValueError("max_deviation 必须为正数")
    lower = _expand_vector(lower_limits, width, "lower_limits")
    upper = _expand_vector(upper_limits, width, "upper_limits")
    if (lower is None) != (upper is None):
        raise ValueError("lower_limits 与 upper_limits 必须同时提供或同时省略")
    if lower is not None and upper is not None and np.any(lower >= upper):
        raise ValueError("每个动作维度都必须满足 lower_limit < upper_limit")

    # 在每个片段内单独展开连续角度，防止 +pi/-pi 回绕被 EMA 拉向错误中间值。
    working = source.copy()
    for segment_id in np.unique(segments[segments >= 0]):
        indices = np.flatnonzero(segments == segment_id)
        # 非连续的重复 segment_id 仍按每一段相邻区间处理，避免跨中间无效样本连接。
        if not len(indices):
            continue
        split_points = np.flatnonzero(np.diff(indices) > 1) + 1
        for run in np.split(indices, split_points):
            for action_index in continuous:
                working[run, action_index] = np.unwrap(
                    working[run, action_index],
                    period=position_period,
                )

    # EMA 仅处理非离散通道。负 segment id 和每个连续段首样本都不引用前一行。
    smoothed = working.copy()
    smooth_dimensions = [index for index in range(width) if index not in set(discrete)]
    for sample_index in range(sample_count):
        if segments[sample_index] < 0:
            continue
        begins_segment = (
            sample_index == 0
            or segments[sample_index - 1] != segments[sample_index]
            or segments[sample_index - 1] < 0
        )
        if begins_segment:
            smoothed[sample_index, smooth_dimensions] = working[sample_index, smooth_dimensions]
        else:
            smoothed[sample_index, smooth_dimensions] = (
                alpha * working[sample_index, smooth_dimensions]
                + (1.0 - alpha) * smoothed[sample_index - 1, smooth_dimensions]
            )

    # 离散维度必须逐值保持，显式赋回可防止未来修改平滑维度选择时误处理夹爪。
    if discrete:
        smoothed[:, list(discrete)] = source[:, list(discrete)]

    # 偏离以相位展开后的工作表示计算，避免 ±pi 包络造成虚假的约 2pi 差异。
    absolute_deviation = np.abs(smoothed - working)
    maximum_deviation = np.max(absolute_deviation, axis=0) if sample_count else np.zeros(width)
    deviation_violation = (
        np.zeros_like(absolute_deviation, dtype=bool)
        if deviation_caps is None
        else absolute_deviation > deviation_caps[None, :]
    )
    limit_violation = np.zeros_like(smoothed, dtype=bool)
    if lower is not None and upper is not None:
        limit_violation = (smoothed < lower[None, :]) | (smoothed > upper[None, :])

    smoothed_mask = np.any(absolute_deviation > 0, axis=1) & (segments >= 0)
    valid = not np.any(deviation_violation) and not np.any(limit_violation)
    return {
        "valid": bool(valid),
        "method": "causal_ema",
        "alpha": alpha,
        "actions": smoothed,
        "segment_ids": segments,
        "smoothed_mask": smoothed_mask,
        "maximum_deviation_per_dimension": maximum_deviation,
        "deviation_violation_mask": deviation_violation,
        "limit_violation_mask": limit_violation,
        "discrete_indices": list(discrete),
        "continuous_indices": list(continuous),
    }


__all__ = ["smooth_actions_ema"]
