"""多证据碰撞检测与严重度分级算法。

碰撞不能只凭单一电流尖峰或跟踪误差可靠判断。本模块融合直接接触、几何距离、
末端力/冲量、关节外力矩残差、跟踪误差和动作突变等独立证据。没有直接接触或
几何穿透证据时，报告始终标记为 ``confirmed=False``，即使风险等级很高，也只
表示“高风险疑似碰撞”。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


SEVERITY_LABELS = ("normal", "warning", "serious", "critical")


def _timestamps(values: Sequence[int] | np.ndarray, sample_count: int | None = None) -> np.ndarray:
    """校验严格递增时间戳，并在需要时约束样本数。"""
    result = np.asarray(values)
    if result.ndim != 1 or (sample_count is not None and len(result) != sample_count):
        raise ValueError("timestamps_ns 必须是一维数组，且与所有碰撞信号等长")
    if not np.issubdtype(result.dtype, np.integer):
        raise ValueError("timestamps_ns 必须使用整数纳秒")
    result = result.astype(np.int64, copy=False)
    if np.any(result < 0) or (len(result) > 1 and np.any(np.diff(result) <= 0)):
        raise ValueError("timestamps_ns 必须非负且严格递增")
    return result


def _scalar_signal(
    values: Sequence[float] | Sequence[Sequence[float]] | np.ndarray | None,
    sample_count: int,
    name: str,
    *,
    vector_norm: bool,
) -> np.ndarray | None:
    """读取标量信号，或把逐采样向量压缩为欧氏范数。"""
    if values is None:
        return None
    result = np.asarray(values, dtype=np.float64)
    if vector_norm and result.ndim == 2:
        result = np.linalg.norm(result, axis=1)
    if result.shape != (sample_count,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} 必须是长度为 {sample_count} 的有限信号")
    return result


def _max_normalized_signal(
    values: Sequence[Sequence[float]] | np.ndarray | None,
    limits: float | Sequence[float] | np.ndarray | None,
    sample_count: int,
    name: str,
) -> np.ndarray | None:
    """将多关节信号按逐关节限制归一化，并取每帧最大绝对比值。"""
    if values is None:
        if limits is not None:
            raise ValueError(f"配置了 {name} 限制但没有提供对应信号")
        return None
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != sample_count or not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} 必须是形状为 [采样数, 关节数] 的有限矩阵")
    if limits is None:
        raise ValueError(f"提供 {name} 时必须配置对应的逐关节限制")
    caps = np.asarray(limits, dtype=np.float64)
    if caps.ndim == 0:
        caps = np.full(matrix.shape[1], float(caps), dtype=np.float64)
    if caps.shape != (matrix.shape[1],) or not np.all(np.isfinite(caps)) or np.any(caps <= 0):
        raise ValueError(f"{name} 限制必须是正有限标量或与关节维度等长的向量")
    return np.max(np.abs(matrix) / caps[None, :], axis=1)


def _validate_pair(warning: float | None, critical: float | None, name: str) -> tuple[float, float] | None:
    """校验同一物理量的预警与关键阈值。"""
    if warning is None and critical is None:
        return None
    if warning is None or critical is None:
        raise ValueError(f"{name} 的 warning 与 critical 阈值必须同时配置")
    if not np.isfinite(warning) or not np.isfinite(critical) or warning <= 0 or critical <= warning:
        raise ValueError(f"{name} 阈值必须满足 0 < warning < critical")
    return float(warning), float(critical)


def detect_collision_severity(
    timestamps_ns: Sequence[int] | np.ndarray,
    *,
    contact_flags: Sequence[bool] | np.ndarray | None = None,
    minimum_distances_m: Sequence[float] | np.ndarray | None = None,
    force_values_n: Sequence[float] | Sequence[Sequence[float]] | np.ndarray | None = None,
    torque_residuals: Sequence[Sequence[float]] | np.ndarray | None = None,
    tracking_errors: Sequence[Sequence[float]] | np.ndarray | None = None,
    motion_discontinuity_ratios: Sequence[float] | np.ndarray | None = None,
    distance_warning_m: float = 0.05,
    collision_distance_m: float = 0.0,
    force_warning_n: float | None = None,
    force_critical_n: float | None = None,
    impulse_warning_ns: float | None = None,
    impulse_critical_ns: float | None = None,
    torque_residual_limits: float | Sequence[float] | np.ndarray | None = None,
    tracking_error_limits: float | Sequence[float] | np.ndarray | None = None,
    ratio_warning: float = 0.8,
    ratio_critical: float = 1.5,
    min_warning_samples: int = 2,
    reject_level: int = 2,
) -> dict[str, Any]:
    """融合多源碰撞证据，并输出逐事件分级和置信度。

    Args:
        timestamps_ns: 严格递增的整数纳秒时间戳。
        contact_flags: 逐帧接触传感器布尔值，属于直接证据。
        minimum_distances_m: 机器人与环境/自碰几何的逐帧最小距离。
        force_values_n: 逐帧力范数或 ``[N, 维度]`` 力向量；向量先取 L2 范数。
        torque_residuals: ``[N, 关节数]`` 外力矩或模型残差。
        tracking_errors: ``[N, 关节数]`` 控制跟踪误差。
        motion_discontinuity_ratios: 动作突变算子的逐帧最大限制比值。
        distance_warning_m: 近碰预警距离。
        collision_distance_m: 几何接触/穿透阈值，必须小于预警距离。
        force_warning_n/force_critical_n: 力的成对阈值；提供力信号时必需。
        impulse_warning_ns/impulse_critical_ns: 单采样梯形冲量的成对阈值。
        torque_residual_limits: 标量或逐关节力矩残差限制。
        tracking_error_limits: 标量或逐关节跟踪误差限制。
        ratio_warning/ratio_critical: 归一化残差、误差和突变的分级阈值。
        min_warning_samples: 一级事件的最少连续样本数。
        reject_level: 报告拒绝门槛。

    Returns:
        包含可用证据、整体严重度和连续事件的字典。只有接触标志或几何接触
        命中时事件 ``confirmed=True``；其他证据只能形成疑似碰撞。

    Notes:
        冲量使用相邻力范数的梯形积分近似，表示该采样间隔的局部冲量，不是
        对整场碰撞持续累计。置信度仅表示证据充分度，不是物理损伤概率。
    """
    # 空时间轴没有可评价样本，返回“不可检测”而非输入错误，方便批处理保留报告。
    timestamps = _timestamps(timestamps_ns)
    sample_count = len(timestamps)
    if sample_count == 0:
        return {
            "checkable": False,
            "valid": True,
            "severity_level": 0,
            "severity": "normal",
            "sample_count": 0,
            "available_evidence": [],
            "event_count": 0,
            "events": [],
        }

    if not np.isfinite(distance_warning_m) or not np.isfinite(collision_distance_m):
        raise ValueError("碰撞距离阈值必须是有限数值")
    if distance_warning_m <= collision_distance_m:
        raise ValueError("distance_warning_m 必须大于 collision_distance_m")
    if not 0 < ratio_warning < 1 or ratio_critical <= 1:
        raise ValueError("ratio_warning 必须在 (0, 1)，ratio_critical 必须 > 1")
    if min_warning_samples < 1:
        raise ValueError("min_warning_samples 必须 >= 1")
    if reject_level not in {1, 2, 3}:
        raise ValueError("reject_level 必须是 1、2 或 3")

    # 将所有可选证据规范到逐采样标量；多关节/多轴信号在专用辅助函数中归一化。
    contacts = None
    if contact_flags is not None:
        contacts = np.asarray(contact_flags)
        if contacts.shape != (sample_count,) or contacts.dtype.kind not in {"b", "i", "u"}:
            raise ValueError("contact_flags 必须是与时间戳等长的布尔信号")
        contacts = contacts.astype(bool)

    distances = _scalar_signal(minimum_distances_m, sample_count, "minimum_distances_m", vector_norm=False)
    forces = _scalar_signal(force_values_n, sample_count, "force_values_n", vector_norm=True)
    motion_ratios = _scalar_signal(
        motion_discontinuity_ratios,
        sample_count,
        "motion_discontinuity_ratios",
        vector_norm=False,
    )
    if forces is not None and np.any(forces < 0):
        raise ValueError("force_values_n 作为力范数时不能为负")
    if motion_ratios is not None and np.any(motion_ratios < 0):
        raise ValueError("motion_discontinuity_ratios 不能为负")

    force_thresholds = _validate_pair(force_warning_n, force_critical_n, "force")
    impulse_thresholds = _validate_pair(impulse_warning_ns, impulse_critical_ns, "impulse")
    if forces is not None and force_thresholds is None:
        raise ValueError("提供 force_values_n 时必须配置 force_warning_n 和 force_critical_n")
    if forces is None and (force_thresholds is not None or impulse_thresholds is not None):
        raise ValueError("配置力或冲量阈值时必须提供 force_values_n")

    torque_ratios = _max_normalized_signal(
        torque_residuals,
        torque_residual_limits,
        sample_count,
        "torque_residuals",
    )
    tracking_ratios = _max_normalized_signal(
        tracking_errors,
        tracking_error_limits,
        sample_count,
        "tracking_errors",
    )

    # 冲量只在用户显式配置阈值后计算。每个值对应前一采样到当前采样的积分，
    # 第一帧没有左邻居，因此保持为零。
    impulse = None
    if forces is not None and impulse_thresholds is not None:
        impulse = np.zeros(sample_count, dtype=np.float64)
        if sample_count > 1:
            dt_sec = np.diff(timestamps).astype(np.float64) / 1e9
            impulse[1:] = 0.5 * (forces[:-1] + forces[1:]) * dt_sec

    # 列表同时决定 checkable，并被写入报告说明本次结论用了哪些传感器证据。
    available_evidence = [
        name
        for name, signal in (
            ("contact", contacts),
            ("distance", distances),
            ("force", forces),
            ("impulse", impulse),
            ("torque_residual", torque_ratios),
            ("tracking_error", tracking_ratios),
            ("motion_discontinuity", motion_ratios),
        )
        if signal is not None
    ]

    levels = np.zeros(sample_count, dtype=np.int8)
    sample_evidence: list[list[str]] = [[] for _ in range(sample_count)]
    sample_categories: list[set[str]] = [set() for _ in range(sample_count)]
    confirmed = np.zeros(sample_count, dtype=bool)
    confidences = np.zeros(sample_count, dtype=np.float64)
    sample_metrics: list[dict[str, float | bool]] = [{} for _ in range(sample_count)]

    for index in range(sample_count):
        critical_signal = False
        direct_contact = False
        metrics = sample_metrics[index]

        if contacts is not None:
            metrics["contact"] = bool(contacts[index])
            if contacts[index]:
                direct_contact = True
                sample_categories[index].add("direct_contact")
                sample_evidence[index].append("contact_flag")

        if distances is not None:
            distance = float(distances[index])
            metrics["minimum_distance_m"] = distance
            if distance <= collision_distance_m:
                direct_contact = True
                sample_categories[index].add("geometry")
                sample_evidence[index].append("geometric_contact_or_penetration")
            elif distance <= distance_warning_m:
                sample_categories[index].add("geometry")
                sample_evidence[index].append("collision_distance_warning")

        if forces is not None and force_thresholds is not None:
            force = float(forces[index])
            metrics["force_n"] = force
            if force >= force_thresholds[1]:
                critical_signal = True
                sample_categories[index].add("wrench")
                sample_evidence[index].append("force_critical")
            elif force >= force_thresholds[0]:
                sample_categories[index].add("wrench")
                sample_evidence[index].append("force_warning")

        if impulse is not None and impulse_thresholds is not None:
            impulse_value = float(impulse[index])
            metrics["impulse_ns"] = impulse_value
            if impulse_value >= impulse_thresholds[1]:
                critical_signal = True
                sample_categories[index].add("wrench")
                sample_evidence[index].append("impulse_critical")
            elif impulse_value >= impulse_thresholds[0]:
                sample_categories[index].add("wrench")
                sample_evidence[index].append("impulse_warning")

        for category, evidence_name, ratios in (
            ("torque_residual", "torque_residual", torque_ratios),
            ("tracking_error", "tracking_error", tracking_ratios),
            ("motion", "motion_discontinuity", motion_ratios),
        ):
            if ratios is None:
                continue
            ratio = float(ratios[index])
            metrics[f"{evidence_name}_ratio"] = ratio
            if ratio >= ratio_critical:
                critical_signal = True
                sample_categories[index].add(category)
                sample_evidence[index].append(f"{evidence_name}_critical")
            elif ratio >= ratio_warning:
                sample_categories[index].add(category)
                sample_evidence[index].append(f"{evidence_name}_warning")

        # 分级优先级：任何关键幅值 -> critical；直接接触或至少两类独立证据
        # -> serious；单类弱证据 -> warning。证据字符串数量不等于独立类别数。
        category_count = len(sample_categories[index])
        if critical_signal:
            level = 3
        elif direct_contact or category_count >= 2:
            level = 2
        elif category_count == 1:
            level = 1
        else:
            level = 0
        levels[index] = level
        confirmed[index] = direct_contact

        # 置信度只表达证据充分度，不表达碰撞造成的物理损伤概率。
        if level:
            confidences[index] = 1.0 if direct_contact else min(0.95, 0.35 + 0.2 * category_count + 0.1 * (level == 3))

    events: list[dict[str, Any]] = []
    cursor = 0
    while cursor < sample_count:
        if levels[cursor] == 0:
            cursor += 1
            continue
        start = cursor
        while cursor + 1 < sample_count and levels[cursor + 1] > 0:
            cursor += 1
        end = cursor
        highest_level = int(np.max(levels[start : end + 1]))

        # 短暂一级脉冲可能来自测量噪声；二级/三级事件不做持续时间过滤。
        if highest_level > 1 or end - start + 1 >= min_warning_samples:
            candidates = [index for index in range(start, end + 1) if levels[index] == highest_level]
            peak_index = max(candidates, key=lambda index: confidences[index])
            event_confirmed = bool(np.any(confirmed[start : end + 1]))
            evidence = sorted(
                {item for index in range(start, end + 1) for item in sample_evidence[index]}
            )
            events.append(
                {
                    "type": "collision" if event_confirmed else "collision_suspected",
                    "confirmed": event_confirmed,
                    "level": highest_level,
                    "severity": SEVERITY_LABELS[highest_level],
                    "confidence": float(np.max(confidences[start : end + 1])),
                    "start_index": start,
                    "end_index": end,
                    "peak_index": peak_index,
                    "start_time_ns": int(timestamps[start]),
                    "end_time_ns": int(timestamps[end]),
                    "peak_time_ns": int(timestamps[peak_index]),
                    "evidence": evidence,
                    "peak_metrics": sample_metrics[peak_index],
                }
            )
        cursor += 1

    # 被持续样本去抖过滤的一级脉冲不参与最终等级，保持事件与总体结论一致。
    peak_level = max((event["level"] for event in events), default=0)
    return {
        "checkable": bool(available_evidence),
        "valid": peak_level < reject_level,
        "severity_level": peak_level,
        "severity": SEVERITY_LABELS[peak_level],
        "sample_count": sample_count,
        "available_evidence": available_evidence,
        "thresholds": {
            "distance_warning_m": distance_warning_m,
            "collision_distance_m": collision_distance_m,
            "force_warning_n": force_warning_n,
            "force_critical_n": force_critical_n,
            "impulse_warning_ns": impulse_warning_ns,
            "impulse_critical_ns": impulse_critical_ns,
            "ratio_warning": ratio_warning,
            "ratio_serious": 1.0,
            "ratio_critical": ratio_critical,
            "min_warning_samples": min_warning_samples,
            "reject_level": reject_level,
        },
        "event_count": len(events),
        "events": events,
    }


__all__ = ["detect_collision_severity"]
