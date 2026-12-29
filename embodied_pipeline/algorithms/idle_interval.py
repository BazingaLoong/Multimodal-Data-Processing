"""机器人任务中的持续发呆区间检测算法。

“发呆”由持续静止且无任务进展共同定义，而不是一次低速采样。本模块至少要求
关节位置或速度作为运动证据，并可融合动作变化、视觉变化和任务进度。显式允许
等待或任务未激活的区间会被排除。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np


SEVERITY_LABELS = ("normal", "warning", "serious", "critical")


def _timestamps(values: Sequence[int] | np.ndarray) -> np.ndarray:
    """校验严格递增的整数纳秒时间戳，确保区间持续时间可信。"""
    result = np.asarray(values)
    if result.ndim != 1 or not np.issubdtype(result.dtype, np.integer):
        raise ValueError("timestamps_ns 必须是一维整数纳秒数组")
    result = result.astype(np.int64, copy=False)
    if np.any(result < 0) or (len(result) > 1 and np.any(np.diff(result) <= 0)):
        raise ValueError("timestamps_ns 必须非负且严格递增")
    return result


def _matrix(values: Sequence[Sequence[float]] | np.ndarray, sample_count: int, name: str) -> np.ndarray:
    """将时序信号转换为与时间戳等长的二维有限矩阵。"""
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or result.shape[0] != sample_count or result.shape[1] == 0:
        raise ValueError(f"{name} 必须是形状为 [采样数, 信号维度] 的二维矩阵")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} 包含 NaN 或 Inf")
    return result


def _positive_vector(values: float | Sequence[float] | np.ndarray, width: int, name: str) -> np.ndarray:
    """把正标量或逐维阈值展开为向量。"""
    result = np.asarray(values, dtype=np.float64)
    if result.ndim == 0:
        result = np.full(width, float(result), dtype=np.float64)
    if result.shape != (width,) or not np.all(np.isfinite(result)) or np.any(result <= 0):
        raise ValueError(f"{name} 必须是正有限标量或长度为 {width} 的正有限向量")
    return result


def _boolean_mask(values: Sequence[bool] | np.ndarray | None, sample_count: int, default: bool, name: str) -> np.ndarray:
    """校验布尔上下文掩码；未提供时用调用语义对应的默认值。"""
    if values is None:
        return np.full(sample_count, default, dtype=bool)
    result = np.asarray(values)
    if result.shape != (sample_count,) or result.dtype.kind not in {"b", "i", "u"}:
        raise ValueError(f"{name} 必须是与时间戳等长的布尔数组")
    return result.astype(bool)


def _scalar_signal(values: Sequence[float] | np.ndarray | None, sample_count: int, name: str) -> np.ndarray | None:
    """校验可选的一维有限时序证据。"""
    if values is None:
        return None
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (sample_count,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} 必须是与时间戳等长的一维有限数组")
    return result


def detect_idle_intervals(
    timestamps_ns: Sequence[int] | np.ndarray,
    *,
    joint_positions: Sequence[Sequence[float]] | np.ndarray | None = None,
    joint_velocities: Sequence[Sequence[float]] | np.ndarray | None = None,
    motion_velocity_thresholds: float | Sequence[float] | np.ndarray = 0.01,
    continuous_indices: Iterable[int] = (),
    position_period: float = 2 * np.pi,
    actions: Sequence[Sequence[float]] | np.ndarray | None = None,
    action_change_thresholds: float | Sequence[float] | np.ndarray | None = None,
    visual_change_scores: Sequence[float] | np.ndarray | None = None,
    visual_change_threshold: float = 0.01,
    progress_values: Sequence[float] | np.ndarray | None = None,
    progress_epsilon: float = 1e-4,
    task_active_mask: Sequence[bool] | np.ndarray | None = None,
    allowed_wait_mask: Sequence[bool] | np.ndarray | None = None,
    min_idle_duration_sec: float = 2.0,
    serious_duration_sec: float = 5.0,
    critical_duration_sec: float = 10.0,
    max_sample_gap_sec: float = 0.5,
    max_event_examples: int = 100,
) -> dict[str, Any]:
    """融合运动、动作、视觉和进展证据，输出持续发呆区间。

    Args:
        timestamps_ns: 严格递增的整数纳秒时间戳。
        joint_positions/joint_velocities: 至少提供一项；速度缺失时从位置差分。
        motion_velocity_thresholds: 标量或逐关节静止速度阈值。
        continuous_indices/position_period: 位置差分前的周期关节展开配置。
        actions/action_change_thresholds: 可选动作信号及逐通道静止变化阈值。
        visual_change_scores/visual_change_threshold: 可选非负视觉变化分数及阈值。
        progress_values/progress_epsilon: 可选任务进度及“无进展”变化阈值。
        task_active_mask: 任务应主动执行的采样掩码；省略时默认全部激活。
        allowed_wait_mask: 合法等待掩码；为真时无条件排除发呆候选。
        min_idle_duration_sec: 形成一级事件的最小持续时间。
        serious_duration_sec/critical_duration_sec: 二、三级事件持续时间阈值。
        max_sample_gap_sec: 连续候选样本允许的最大时间间隔。
        max_event_examples: 报告最多保存事件详情数；总事件数仍完整统计。

    Returns:
        证据覆盖、速度来源、事件总数/样例、总发呆时长和占比。只有运动证据时
        事件为 ``idle_suspected``；同时存在显式任务激活和进度证据时标记为
        ``idle_confirmed``。

    Notes:
        所有已提供证据采用逻辑 AND：任一模态显示机器人仍在动作或进展，该采样
        就不属于发呆候选。这种保守策略降低误报，但证据噪声会降低召回率。
    """
    # 运动证据是最低检测前提；没有关节位置和速度时不以视觉静止替代机器人静止。
    timestamps = _timestamps(timestamps_ns)
    sample_count = len(timestamps)
    if joint_positions is None and joint_velocities is None:
        return {
            "checkable": False,
            "valid": True,
            "severity_level": 0,
            "severity": "normal",
            "sample_count": sample_count,
            "unavailable_reason": "joint_motion_signal_missing",
            "event_count": 0,
            "events": [],
        }

    for name, value in (
        ("min_idle_duration_sec", min_idle_duration_sec),
        ("serious_duration_sec", serious_duration_sec),
        ("critical_duration_sec", critical_duration_sec),
        ("max_sample_gap_sec", max_sample_gap_sec),
    ):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} 必须是非负有限数值")
    if not min_idle_duration_sec < serious_duration_sec < critical_duration_sec:
        raise ValueError("持续时间阈值必须满足 min < serious < critical")
    if not np.isfinite(visual_change_threshold) or visual_change_threshold < 0:
        raise ValueError("visual_change_threshold 必须是非负有限数值")
    if not np.isfinite(progress_epsilon) or progress_epsilon < 0:
        raise ValueError("progress_epsilon 必须是非负有限数值")
    if not isinstance(max_event_examples, int) or max_event_examples < 0:
        raise ValueError("max_event_examples 必须是非负整数")
    if not np.isfinite(position_period) or position_period <= 0:
        raise ValueError("position_period 必须是正有限数值")

    # 提供实测速度时优先使用；只有缺失速度才从位置差分，且在报告中标注来源。
    positions = None if joint_positions is None else _matrix(joint_positions, sample_count, "joint_positions")
    velocities = None if joint_velocities is None else _matrix(joint_velocities, sample_count, "joint_velocities")
    joint_width = velocities.shape[1] if velocities is not None else positions.shape[1]  # type: ignore[union-attr]
    if positions is not None and positions.shape[1] != joint_width:
        raise ValueError("joint_positions 与 joint_velocities 的关节维度必须一致")

    continuous = tuple(continuous_indices)
    if len(set(continuous)) != len(continuous) or any(index < 0 or index >= joint_width for index in continuous):
        raise ValueError("continuous_indices 包含重复值或越界索引")

    velocity_source = "provided"
    if velocities is None:
        assert positions is not None
        normalized_positions = positions.copy()
        for index in continuous:
            normalized_positions[:, index] = np.unwrap(normalized_positions[:, index], period=position_period)
        velocities = np.full_like(normalized_positions, np.nan)
        if sample_count > 1:
            dt_sec = np.diff(timestamps).astype(np.float64) / 1e9
            velocities[1:] = np.diff(normalized_positions, axis=0) / dt_sec[:, None]
        velocity_source = "derived_from_position"

    velocity_thresholds = _positive_vector(
        motion_velocity_thresholds,
        joint_width,
        "motion_velocity_thresholds",
    )
    motion_ratios = np.max(np.abs(velocities) / velocity_thresholds[None, :], axis=1)
    motion_quiet = np.isfinite(motion_ratios) & (motion_ratios <= 1.0)

    evidence_masks: dict[str, np.ndarray] = {"joint_motion": motion_quiet}
    evidence_values: dict[str, np.ndarray] = {"motion_ratio": motion_ratios}

    if actions is not None:
        action_matrix = _matrix(actions, sample_count, "actions")
        if action_change_thresholds is None:
            raise ValueError("提供 actions 时必须配置 action_change_thresholds")
        action_thresholds = _positive_vector(
            action_change_thresholds,
            action_matrix.shape[1],
            "action_change_thresholds",
        )
        action_ratios = np.full(sample_count, np.nan, dtype=np.float64)
        if sample_count > 1:
            action_ratios[1:] = np.max(np.abs(np.diff(action_matrix, axis=0)) / action_thresholds[None, :], axis=1)
        evidence_masks["action_change"] = np.isfinite(action_ratios) & (action_ratios <= 1.0)
        evidence_values["action_change_ratio"] = action_ratios
    elif action_change_thresholds is not None:
        raise ValueError("配置 action_change_thresholds 时必须提供 actions")

    visual_scores = _scalar_signal(visual_change_scores, sample_count, "visual_change_scores")
    if visual_scores is not None:
        if np.any(visual_scores < 0):
            raise ValueError("visual_change_scores 不能为负")
        evidence_masks["visual_change"] = visual_scores <= visual_change_threshold
        evidence_values["visual_change_score"] = visual_scores

    progress = _scalar_signal(progress_values, sample_count, "progress_values")
    if progress is not None:
        progress_delta = np.full(sample_count, np.nan, dtype=np.float64)
        if sample_count > 1:
            progress_delta[1:] = np.abs(np.diff(progress))
        evidence_masks["task_progress"] = np.isfinite(progress_delta) & (progress_delta <= progress_epsilon)
        evidence_values["progress_delta"] = progress_delta

    task_active = _boolean_mask(task_active_mask, sample_count, True, "task_active_mask")
    allowed_wait = _boolean_mask(allowed_wait_mask, sample_count, False, "allowed_wait_mask")

    # 所有已提供的证据都必须静止。首帧差分不可计算时为 False，不向前猜测状态。
    candidate = task_active & ~allowed_wait
    for quiet_mask in evidence_masks.values():
        candidate &= quiet_mask

    max_gap_ns = int(round(max_sample_gap_sec * 1e9))
    events: list[dict[str, Any]] = []
    total_idle_duration_ns = 0
    total_event_count = 0
    overall_peak_level = 0
    cursor = 0
    confirmed_context = task_active_mask is not None and progress is not None

    while cursor < sample_count:
        if not candidate[cursor]:
            cursor += 1
            continue
        start = cursor
        # 即使两侧样本都静止，只要采样间隔过大也必须切段，防止把缺数时间算成发呆。
        while (
            cursor + 1 < sample_count
            and candidate[cursor + 1]
            and timestamps[cursor + 1] - timestamps[cursor] <= max_gap_ns
        ):
            cursor += 1
        end = cursor
        duration_ns = int(timestamps[end] - timestamps[start])
        duration_sec = duration_ns / 1e9
        if duration_sec >= min_idle_duration_sec:
            total_event_count += 1
            total_idle_duration_ns += duration_ns
            if duration_sec >= critical_duration_sec:
                level = 3
            elif duration_sec >= serious_duration_sec:
                level = 2
            else:
                level = 1
            overall_peak_level = max(overall_peak_level, level)

            # 置信度按独立证据数量增加；明确任务上下文和进度停滞时视为已确认。
            evidence_names = sorted(evidence_masks)
            confidence = min(0.95, 0.4 + 0.12 * len(evidence_names) + (0.15 if confirmed_context else 0.0))
            event: dict[str, Any] = {
                "type": "idle_confirmed" if confirmed_context else "idle_suspected",
                "confirmed": confirmed_context,
                "level": level,
                "severity": SEVERITY_LABELS[level],
                "confidence": round(confidence, 6),
                "start_index": start,
                "end_index": end,
                "start_time_ns": int(timestamps[start]),
                "end_time_ns": int(timestamps[end]),
                "duration_sec": duration_sec,
                "quiet_evidence": evidence_names,
                "metrics": {},
            }
            for metric_name, values in evidence_values.items():
                finite = values[start : end + 1][np.isfinite(values[start : end + 1])]
                if finite.size:
                    event["metrics"][f"max_{metric_name}"] = float(np.max(finite))
            if len(events) < max_event_examples:
                events.append(event)
        cursor += 1

    # 占比使用原始首尾跨度，包含非候选区间；零跨度单样本显式返回 0。
    raw_span_ns = int(timestamps[-1] - timestamps[0]) if sample_count > 1 else 0
    return {
        "checkable": True,
        "valid": total_event_count == 0,
        "severity_level": overall_peak_level,
        "severity": SEVERITY_LABELS[overall_peak_level],
        "sample_count": sample_count,
        "velocity_source": velocity_source,
        "available_evidence": sorted(evidence_masks),
        "task_context_available": task_active_mask is not None,
        "event_count": total_event_count,
        "reported_event_count": len(events),
        "total_idle_duration_sec": total_idle_duration_ns / 1e9,
        "idle_span_ratio": total_idle_duration_ns / raw_span_ns if raw_span_ns else 0.0,
        "thresholds": {
            "min_idle_duration_sec": min_idle_duration_sec,
            "serious_duration_sec": serious_duration_sec,
            "critical_duration_sec": critical_duration_sec,
            "max_sample_gap_sec": max_sample_gap_sec,
            "visual_change_threshold": visual_change_threshold,
            "progress_epsilon": progress_epsilon,
        },
        "events": events,
    }


__all__ = ["detect_idle_intervals"]
