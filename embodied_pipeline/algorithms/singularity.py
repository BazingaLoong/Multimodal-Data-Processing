"""基于 Jacobian 的机器人运动学奇点检测算法。

调用方必须先根据机器人模型和关节状态计算 Jacobian。本模块不猜测机器人拓扑，
而是对逐采样 Jacobian 做单位归一化、奇异值分解、数值秩检测，并可选评估给定
任务空间速度经过阻尼最小二乘逆解后的关节速度放大风险。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


SEVERITY_LABELS = ("normal", "warning", "serious", "critical")


def _timestamps(values: Sequence[int] | np.ndarray, sample_count: int | None = None) -> np.ndarray:
    """校验用于事件定位的严格递增整数纳秒时间戳。"""
    result = np.asarray(values)
    if result.ndim != 1 or (sample_count is not None and len(result) != sample_count):
        raise ValueError("timestamps_ns 必须是一维数组，且长度与 jacobians 相同")
    if not np.issubdtype(result.dtype, np.integer):
        raise ValueError("timestamps_ns 必须使用整数纳秒")
    result = result.astype(np.int64, copy=False)
    if np.any(result < 0) or (len(result) > 1 and np.any(np.diff(result) <= 0)):
        raise ValueError("timestamps_ns 必须非负且严格递增")
    return result


def _positive_vector(
    values: float | Sequence[float] | np.ndarray | None,
    width: int,
    name: str,
) -> np.ndarray | None:
    """把标量或逐关节正限制展开成向量。"""
    if values is None:
        return None
    result = np.asarray(values, dtype=np.float64)
    if result.ndim == 0:
        result = np.full(width, float(result), dtype=np.float64)
    if result.shape != (width,) or not np.all(np.isfinite(result)) or np.any(result <= 0):
        raise ValueError(f"{name} 必须是正有限标量或长度为 {width} 的正有限向量")
    return result


def _threshold_level(
    value: float,
    warning: float,
    serious: float,
    critical: float,
    *,
    smaller_is_worse: bool,
) -> int:
    """根据指标方向把三档阈值映射为四级严重度。"""
    if smaller_is_worse:
        if value <= critical:
            return 3
        if value <= serious:
            return 2
        if value <= warning:
            return 1
    else:
        if value >= critical:
            return 3
        if value >= serious:
            return 2
        if value >= warning:
            return 1
    return 0


def detect_singularities(
    timestamps_ns: Sequence[int] | np.ndarray,
    jacobians: Sequence[Sequence[Sequence[float]]] | np.ndarray | None,
    *,
    joint_names: Sequence[str] | None = None,
    characteristic_length_m: float = 1.0,
    linear_rows: Sequence[int] = (0, 1, 2),
    expected_rank: int | None = None,
    rank_tolerance: float = 1e-6,
    sigma_warning: float = 0.1,
    sigma_serious: float = 0.05,
    sigma_critical: float = 0.01,
    condition_warning: float = 50.0,
    condition_serious: float = 100.0,
    condition_critical: float = 500.0,
    task_twists: Sequence[Sequence[float]] | np.ndarray | None = None,
    joint_velocity_limits: float | Sequence[float] | np.ndarray | None = None,
    damping: float = 1e-3,
    velocity_warning_ratio: float = 0.8,
    velocity_critical_ratio: float = 1.2,
    reject_level: int = 2,
) -> dict[str, Any]:
    """检测 Jacobian 奇点和任务速度导致的关节速度放大。

    Args:
        timestamps_ns: 与 Jacobian 逐帧对应的整数纳秒时间戳。
        jacobians: ``[N, M, J]`` Jacobian；``None`` 表示当前数据不可检测。
        joint_names: J 个关节名称，仅用于报告定位。
        characteristic_length_m: 将线速度行换算为无量纲尺度的特征长度。
        linear_rows: Jacobian 中线速度行索引；其余行按角速度量纲解释。
        expected_rank: 任务要求的数值秩；省略时取 ``min(M, J)``。
        rank_tolerance: 相对最大奇异值的数值秩阈值。
        sigma_warning/serious/critical: 最小奇异值阈值，数值越小风险越高。
        condition_warning/serious/critical: 条件数阈值，数值越大风险越高。
        task_twists: 可选 ``[N, M]`` 目标任务空间速度。
        joint_velocity_limits: DLS 逆解后用于归一化的标量或 J 维速度限制。
        damping: 阻尼最小二乘的正阻尼系数。
        velocity_warning_ratio/velocity_critical_ratio: 逆解速度限制比值阈值。
        reject_level: 报告拒绝门槛。

    Returns:
        每帧 SVD 指标、可选速度放大指标、连续事件和总体严重度。缺 Jacobian 时
        返回 ``checkable=False`` 与 ``unavailable_reason=jacobian_missing``。

    Notes:
        空间 Jacobian 的线速度行量纲通常为米，角速度行为无量纲。算法将
        ``linear_rows`` 除以 ``characteristic_length_m`` 后再做 SVD，使阈值不
        直接混合米与弧度。阈值仍需按机器人、Jacobian 定义和任务自由度标定。
    """
    # 缺少机器人模型/Jacobian 时必须显式返回“不可检测”，不能把缺数据当作正常。
    if jacobians is None:
        timestamps = _timestamps(timestamps_ns)
        return {
            "checkable": False,
            "valid": True,
            "severity_level": 0,
            "severity": "normal",
            "sample_count": len(timestamps),
            "unavailable_reason": "jacobian_missing",
            "event_count": 0,
            "events": [],
            "samples": [],
        }

    # 后续每帧都要做 SVD，先一次性拒绝非法维度和非有限值，避免产生局部报告。
    matrices = np.asarray(jacobians, dtype=np.float64)
    if matrices.ndim != 3 or matrices.shape[1] == 0 or matrices.shape[2] == 0:
        raise ValueError("jacobians 必须是形状为 [采样数, 任务维度, 关节数] 的三维矩阵")
    if not np.all(np.isfinite(matrices)):
        raise ValueError("jacobians 包含 NaN 或 Inf")
    timestamps = _timestamps(timestamps_ns, len(matrices))
    task_dimension, joint_count = matrices.shape[1:]

    names = list(joint_names) if joint_names is not None else [f"joint_{index}" for index in range(joint_count)]
    if len(names) != joint_count or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("joint_names 必须与 Jacobian 关节维度等长且名称非空")
    if not np.isfinite(characteristic_length_m) or characteristic_length_m <= 0:
        raise ValueError("characteristic_length_m 必须是正有限数值")
    if not np.isfinite(rank_tolerance) or rank_tolerance <= 0:
        raise ValueError("rank_tolerance 必须是正有限数值")
    if not 0 < sigma_critical < sigma_serious < sigma_warning:
        raise ValueError("奇异值阈值必须满足 0 < critical < serious < warning")
    if not 0 < condition_warning < condition_serious < condition_critical:
        raise ValueError("条件数阈值必须满足 0 < warning < serious < critical")
    if not np.isfinite(damping) or damping <= 0:
        raise ValueError("damping 必须是正有限数值")
    if not 0 < velocity_warning_ratio < 1 or velocity_critical_ratio <= 1:
        raise ValueError("速度 warning ratio 必须在 (0, 1)，critical ratio 必须 > 1")
    if reject_level not in {1, 2, 3}:
        raise ValueError("reject_level 必须是 1、2 或 3")

    normalized_rows = tuple(linear_rows)
    if len(set(normalized_rows)) != len(normalized_rows) or any(
        row < 0 or row >= task_dimension for row in normalized_rows
    ):
        raise ValueError("linear_rows 包含重复值或越界索引")

    # Jacobian 的理论最大秩受行列最小维度限制；用户只能要求不超过该上界的秩。
    maximum_rank = min(task_dimension, joint_count)
    required_rank = maximum_rank if expected_rank is None else expected_rank
    if not isinstance(required_rank, int) or not 1 <= required_rank <= maximum_rank:
        raise ValueError(f"expected_rank 必须是 1 到 {maximum_rank} 的整数")

    twists = None
    if task_twists is not None:
        twists = np.asarray(task_twists, dtype=np.float64)
        if twists.shape != (len(matrices), task_dimension) or not np.all(np.isfinite(twists)):
            raise ValueError("task_twists 必须为有限矩阵，形状是 [采样数, 任务维度]")
    velocity_caps = _positive_vector(joint_velocity_limits, joint_count, "joint_velocity_limits")
    if (twists is None) != (velocity_caps is None):
        raise ValueError("task_twists 与 joint_velocity_limits 必须同时提供或同时省略")

    sample_results: list[dict[str, Any]] = []
    levels = np.zeros(len(matrices), dtype=np.int8)
    for sample_index, raw_jacobian in enumerate(matrices):
        # 复制后归一化，确保调用方提供的 Jacobian 不被原地修改。
        jacobian = raw_jacobian.copy()
        if normalized_rows:
            jacobian[list(normalized_rows), :] /= characteristic_length_m

        singular_values = np.linalg.svd(jacobian, compute_uv=False)
        sigma_max = float(singular_values[0])
        sigma_min = float(singular_values[-1])
        condition_number = float("inf") if sigma_min == 0 else sigma_max / sigma_min
        rank = int(np.linalg.matrix_rank(jacobian, tol=rank_tolerance))

        reasons: list[str] = []
        level = _threshold_level(
            sigma_min,
            sigma_warning,
            sigma_serious,
            sigma_critical,
            smaller_is_worse=True,
        )
        if level:
            reasons.append("minimum_singular_value")
        condition_level = _threshold_level(
            condition_number,
            condition_warning,
            condition_serious,
            condition_critical,
            smaller_is_worse=False,
        )
        if condition_level:
            reasons.append("condition_number")
        level = max(level, condition_level)

        # 数值秩低于任务要求意味着至少一个任务方向已不可控，直接判为关键风险。
        if rank < required_rank:
            level = 3
            reasons.append("rank_deficiency")

        velocity_ratio = None
        solved_joint_velocity = None
        if twists is not None and velocity_caps is not None:
            normalized_twist = twists[sample_index].copy()
            if normalized_rows:
                normalized_twist[list(normalized_rows)] /= characteristic_length_m

            # 阻尼最小二乘 J^T (J J^T + lambda^2 I)^-1 v 比裸伪逆更稳定，
            # 但若求得关节速度仍越限，说明当前任务速度在该构型下不可安全执行。
            regularized = jacobian @ jacobian.T + damping**2 * np.eye(task_dimension)
            solved_joint_velocity = jacobian.T @ np.linalg.solve(regularized, normalized_twist)
            velocity_ratio = float(np.max(np.abs(solved_joint_velocity) / velocity_caps))
            if velocity_ratio >= velocity_critical_ratio:
                level = max(level, 3)
                reasons.append("joint_velocity_amplification")
            elif velocity_ratio >= 1.0:
                level = max(level, 2)
                reasons.append("joint_velocity_amplification")
            elif velocity_ratio >= velocity_warning_ratio:
                level = max(level, 1)
                reasons.append("joint_velocity_amplification")

        levels[sample_index] = level
        sample_result: dict[str, Any] = {
            "index": sample_index,
            "time_ns": int(timestamps[sample_index]),
            "level": int(level),
            "severity": SEVERITY_LABELS[level],
            "sigma_min": sigma_min,
            "sigma_max": sigma_max,
            # JSON 标准不支持 Infinity；降秩时用 None，并由 rank_deficiency 明确表达。
            "condition_number": condition_number if np.isfinite(condition_number) else None,
            "rank": rank,
            "reasons": sorted(set(reasons)),
        }
        if velocity_ratio is not None and solved_joint_velocity is not None:
            sample_result["joint_velocity_ratio"] = velocity_ratio
            sample_result["solved_joint_velocity"] = solved_joint_velocity.tolist()
        sample_results.append(sample_result)

    # 奇点通常具有连续性，因此把相邻非正常采样合并成事件，避免报告逐帧膨胀。
    events: list[dict[str, Any]] = []
    cursor = 0
    while cursor < len(levels):
        if levels[cursor] == 0:
            cursor += 1
            continue
        start = cursor
        while cursor + 1 < len(levels) and levels[cursor + 1] > 0:
            cursor += 1
        end = cursor
        run_levels = levels[start : end + 1]
        highest_level = int(np.max(run_levels))
        candidates = [index for index in range(start, end + 1) if levels[index] == highest_level]
        peak_index = min(candidates, key=lambda index: sample_results[index]["sigma_min"])
        event_reasons = sorted(
            {reason for index in range(start, end + 1) for reason in sample_results[index]["reasons"]}
        )
        events.append(
            {
                "type": "singularity",
                "level": highest_level,
                "severity": SEVERITY_LABELS[highest_level],
                "start_index": start,
                "end_index": end,
                "peak_index": peak_index,
                "start_time_ns": int(timestamps[start]),
                "end_time_ns": int(timestamps[end]),
                "peak_time_ns": int(timestamps[peak_index]),
                "reasons": event_reasons,
                "peak_metrics": {
                    "sigma_min": sample_results[peak_index]["sigma_min"],
                    "condition_number": sample_results[peak_index]["condition_number"],
                    "rank": sample_results[peak_index]["rank"],
                    **(
                        {"joint_velocity_ratio": sample_results[peak_index]["joint_velocity_ratio"]}
                        if "joint_velocity_ratio" in sample_results[peak_index]
                        else {}
                    ),
                },
            }
        )
        cursor += 1

    peak_level = max((event["level"] for event in events), default=0)
    return {
        "checkable": len(matrices) > 0,
        "valid": peak_level < reject_level,
        "severity_level": peak_level,
        "severity": SEVERITY_LABELS[peak_level],
        "sample_count": len(matrices),
        "task_dimension": task_dimension,
        "joint_names": names,
        "expected_rank": required_rank,
        "normalization": {
            "characteristic_length_m": characteristic_length_m,
            "linear_rows": list(normalized_rows),
        },
        "thresholds": {
            "rank_tolerance": rank_tolerance,
            "sigma_warning": sigma_warning,
            "sigma_serious": sigma_serious,
            "sigma_critical": sigma_critical,
            "condition_warning": condition_warning,
            "condition_serious": condition_serious,
            "condition_critical": condition_critical,
            "velocity_warning_ratio": velocity_warning_ratio,
            "velocity_serious_ratio": 1.0,
            "velocity_critical_ratio": velocity_critical_ratio,
            "reject_level": reject_level,
        },
        "event_count": len(events),
        "events": events,
        "samples": sample_results,
    }


__all__ = ["detect_singularities"]
