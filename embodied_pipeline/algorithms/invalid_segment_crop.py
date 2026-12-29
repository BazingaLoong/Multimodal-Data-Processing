"""基于异常事件区间的无效片段裁减算法。

算法把二级及以上异常默认向前、向后各扩展 200 ms，合并重叠区间后求有效补集。
它只返回掩码和独立片段索引，不拼接相隔片段，也不修改原始数据。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


SEVERITY_LEVELS = {"normal": 0, "warning": 1, "serious": 2, "critical": 3}


def _event_level(event: Mapping[str, Any]) -> int:
    """读取数值或文本严重度，并拒绝无法解释的事件。"""
    if "level" in event:
        level = event["level"]
        if isinstance(level, int) and level in {0, 1, 2, 3}:
            return level
        raise ValueError("事件 level 必须是 0 到 3 的整数")
    severity = event.get("severity")
    if severity in SEVERITY_LEVELS:
        return SEVERITY_LEVELS[str(severity)]
    raise ValueError("事件必须包含合法 level 或 severity")


def _event_times(event: Mapping[str, Any], timestamps_ns: np.ndarray) -> tuple[int, int]:
    """优先读取事件时间；只有缺少时间字段时才使用原始采样索引。"""
    if "start_time_ns" in event and "end_time_ns" in event:
        start = event["start_time_ns"]
        end = event["end_time_ns"]
        if not isinstance(start, int) or not isinstance(end, int):
            raise ValueError("事件 start_time_ns/end_time_ns 必须是整数纳秒")
    elif "start_index" in event and "end_index" in event:
        start_index = event["start_index"]
        end_index = event["end_index"]
        if (
            not isinstance(start_index, int)
            or not isinstance(end_index, int)
            or start_index < 0
            or end_index >= len(timestamps_ns)
        ):
            raise ValueError("事件 start_index/end_index 越界")
        start = int(timestamps_ns[start_index])
        end = int(timestamps_ns[end_index])
    else:
        raise ValueError("事件必须包含时间区间或索引区间")
    if start > end:
        raise ValueError("事件开始时间不能晚于结束时间")
    return start, end


def build_valid_segments(
    timestamps_ns: Sequence[int] | np.ndarray,
    invalid_events: Sequence[Mapping[str, Any]],
    *,
    minimum_event_level: int = 2,
    padding_before_ns: int = 200_000_000,
    padding_after_ns: int = 200_000_000,
    reason_padding_ns: Mapping[str, tuple[int, int]] | None = None,
    min_valid_duration_sec: float = 0.5,
) -> dict[str, Any]:
    """根据异常事件生成无效掩码和互不连接的有效片段。

    Args:
        timestamps_ns: 待裁剪主时间轴，必须是严格递增整数纳秒。
        invalid_events: 异常事件列表。每项必须有合法严重度，并提供时间区间或
            原时间轴上的闭区间索引。
        minimum_event_level: 纳入裁剪的最低等级；默认 2，保留一级预警数据。
        padding_before_ns/padding_after_ns: 默认事件前后保护边界。
        reason_padding_ns: 原因到 ``(before_ns, after_ns)`` 的逐类覆盖。
        min_valid_duration_sec: 求补集后保留的最短连续有效片段时长。

    Returns:
        原长度有效掩码、无效样本使用 -1 的片段 ID、片段来源索引、合并后的
        无效区间和被删除短碎片。函数不拼接数据也不修改任何模态。

    Raises:
        ValueError: 时间轴、事件等级/边界或 padding 配置非法。

    Notes:
        事件区间和 padding 都按闭区间处理。所有模态应使用同一结果同步切片，且
        后续插值和平滑必须按 ``segment_ids`` 独立执行。
    """
    # 主时间轴是所有事件索引和最终片段边界的唯一参考，禁止重复或回退。
    timestamps = np.asarray(timestamps_ns)
    if timestamps.ndim != 1 or not np.issubdtype(timestamps.dtype, np.integer):
        raise ValueError("timestamps_ns 必须是一维整数纳秒数组")
    timestamps = timestamps.astype(np.int64, copy=False)
    if np.any(timestamps < 0) or (len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0)):
        raise ValueError("timestamps_ns 必须非负且严格递增")
    if minimum_event_level not in {0, 1, 2, 3}:
        raise ValueError("minimum_event_level 必须是 0 到 3 的整数")
    if padding_before_ns < 0 or padding_after_ns < 0:
        raise ValueError("裁减 padding 必须是非负整数纳秒")
    if not np.isfinite(min_valid_duration_sec) or min_valid_duration_sec < 0:
        raise ValueError("min_valid_duration_sec 必须是非负有限数值")

    if not len(timestamps):
        return {
            "valid": False,
            "sample_count": 0,
            "valid_mask": np.array([], dtype=bool),
            "segment_ids": np.array([], dtype=np.int64),
            "segments": [],
            "invalid_intervals": [],
            "cropped_sample_count": 0,
            "cropped_ratio": 0.0,
        }

    # 复制调用方映射，避免后续读取期间受外部修改影响。
    per_reason = dict(reason_padding_ns or {})
    for reason, padding in per_reason.items():
        if (
            not isinstance(reason, str)
            or len(padding) != 2
            or not all(isinstance(value, int) and value >= 0 for value in padding)
        ):
            raise ValueError("reason_padding_ns 必须映射到两个非负整数纳秒")

    episode_start = int(timestamps[0])
    episode_end = int(timestamps[-1])
    intervals: list[dict[str, Any]] = []
    ignored_event_count = 0
    for event in invalid_events:
        level = _event_level(event)
        if level < minimum_event_level:
            ignored_event_count += 1
            continue
        start, end = _event_times(event, timestamps)
        reason = str(event.get("type") or event.get("reason") or "unknown")
        before, after = per_reason.get(reason, (padding_before_ns, padding_after_ns))
        padded_start = max(episode_start, start - before)
        padded_end = min(episode_end, end + after)
        # 完全位于 episode 外部的事件不会影响当前数据，但仍不视为配置错误。
        if padded_start > episode_end or padded_end < episode_start:
            continue
        intervals.append(
            {
                "start_time_ns": padded_start,
                "end_time_ns": padded_end,
                "levels": [level],
                "reasons": [reason],
            }
        )

    # 合并重叠或首尾相接区间，减少后续掩码和审计记录数量。
    merged: list[dict[str, Any]] = []
    for interval in sorted(intervals, key=lambda item: (item["start_time_ns"], item["end_time_ns"])):
        if not merged or interval["start_time_ns"] > merged[-1]["end_time_ns"] + 1:
            merged.append(interval)
            continue
        merged[-1]["end_time_ns"] = max(merged[-1]["end_time_ns"], interval["end_time_ns"])
        merged[-1]["levels"] = sorted(set(merged[-1]["levels"] + interval["levels"]))
        merged[-1]["reasons"] = sorted(set(merged[-1]["reasons"] + interval["reasons"]))

    # 每个合并区间按闭区间清零；这种表示可以直接索引任意同长度模态。
    valid_mask = np.ones(len(timestamps), dtype=bool)
    for interval in merged:
        valid_mask &= ~(
            (timestamps >= interval["start_time_ns"])
            & (timestamps <= interval["end_time_ns"])
        )

    # 先过滤短补集碎片，再分配片段 ID，保证下游不会看到随后失效的段号。
    minimum_duration_ns = int(round(min_valid_duration_sec * 1e9))
    short_fragments: list[dict[str, int]] = []
    cursor = 0
    while cursor < len(timestamps):
        if not valid_mask[cursor]:
            cursor += 1
            continue
        start_index = cursor
        while cursor + 1 < len(timestamps) and valid_mask[cursor + 1]:
            cursor += 1
        end_index = cursor
        duration_ns = int(timestamps[end_index] - timestamps[start_index])
        if duration_ns < minimum_duration_ns:
            valid_mask[start_index : end_index + 1] = False
            short_fragments.append(
                {
                    "start_index": start_index,
                    "end_index": end_index,
                    "start_time_ns": int(timestamps[start_index]),
                    "end_time_ns": int(timestamps[end_index]),
                    "duration_ns": duration_ns,
                }
            )
        cursor += 1

    # -1 是无效样本哨兵；有效段从 0 按时间顺序连续编号，便于分组处理。
    segment_ids = np.full(len(timestamps), -1, dtype=np.int64)
    segments: list[dict[str, Any]] = []
    cursor = 0
    next_segment_id = 0
    while cursor < len(timestamps):
        if not valid_mask[cursor]:
            cursor += 1
            continue
        start_index = cursor
        while cursor + 1 < len(timestamps) and valid_mask[cursor + 1]:
            cursor += 1
        end_index = cursor
        segment_ids[start_index : end_index + 1] = next_segment_id
        segments.append(
            {
                "segment_id": next_segment_id,
                "start_index": start_index,
                "end_index": end_index,
                "start_time_ns": int(timestamps[start_index]),
                "end_time_ns": int(timestamps[end_index]),
                "duration_sec": float(timestamps[end_index] - timestamps[start_index]) / 1e9,
                "sample_count": end_index - start_index + 1,
                "source_indices": list(range(start_index, end_index + 1)),
            }
        )
        next_segment_id += 1
        cursor += 1

    cropped_count = int(np.count_nonzero(~valid_mask))
    return {
        "valid": bool(segments),
        "sample_count": len(timestamps),
        "valid_sample_count": int(np.count_nonzero(valid_mask)),
        "cropped_sample_count": cropped_count,
        "cropped_ratio": cropped_count / len(timestamps),
        "valid_mask": valid_mask,
        "segment_ids": segment_ids,
        "segments": segments,
        "invalid_intervals": merged,
        "short_valid_fragments": short_fragments,
        "applied_event_count": len(intervals),
        "ignored_event_count": ignored_event_count,
        "configuration": {
            "minimum_event_level": minimum_event_level,
            "padding_before_ns": padding_before_ns,
            "padding_after_ns": padding_after_ns,
            "min_valid_duration_sec": min_valid_duration_sec,
        },
    }


__all__ = ["build_valid_segments"]
