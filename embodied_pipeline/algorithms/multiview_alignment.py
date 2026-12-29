"""基于标定投影矩阵和匹配点的多视觉空间对齐检测算法。

算法使用线性 DLT 三角化和重投影误差验证几何一致性，不包含特征检测或匹配
网络。缺少相机标定或跨视角匹配点时返回不可检测，避免用图像外观相似度冒充
空间对齐结果。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def _unavailable(reason: str, camera_count: int = 0) -> dict[str, Any]:
    """构造统一的不可检测报告；不可检测不等同于已经通过几何检查。"""
    return {
        "checkable": False,
        "valid": True,
        "status": "unavailable",
        "severity_level": 0,
        "severity": "normal",
        "unavailable_reason": reason,
        "camera_count": camera_count,
        "triangulated_point_count": 0,
        "error_examples": [],
    }


def _percentile(values: list[float], percentile: float) -> float | None:
    """对非空误差列表计算百分位；空列表返回 None 以保持标准 JSON。"""
    return float(np.percentile(values, percentile)) if values else None


def detect_multiview_alignment(
    projection_matrices: Mapping[str, np.ndarray] | None,
    image_points: Mapping[str, np.ndarray] | None,
    *,
    camera_timestamps_ns: Mapping[str, int] | None = None,
    max_sync_delta_ns: int = 20_000_000,
    min_correspondences: int = 8,
    min_coverage_ratio: float = 0.8,
    reprojection_inlier_threshold_px: float = 2.0,
    min_inlier_ratio: float = 0.9,
    max_median_error_px: float = 1.5,
    max_p95_error_px: float = 3.0,
    require_positive_depth: bool = False,
    max_error_examples: int = 20,
) -> dict[str, Any]:
    """检测一个同步多相机观测组的时间和空间几何一致性。

    Args:
        projection_matrices: 相机名到有限 ``3×4`` 投影矩阵的映射。
        image_points: 相机名到 ``[K, 2]`` 对应点的映射；各相机 K 必须相同。
        camera_timestamps_ns: 可选的逐相机观测时间戳。
        max_sync_delta_ns: 最晚与最早相机观测允许的最大时间差。
        min_correspondences: 形成可检测结论所需的成功三角化点数，也用于逐相机检查。
        min_coverage_ratio: 成功三角化点数占输入对应点数的下限。
        reprojection_inlier_threshold_px: 单个观测成为重投影内点的像素误差上限。
        min_inlier_ratio: 全部有效重投影中的内点比例下限。
        max_median_error_px/max_p95_error_px: 重投影误差中位数和 P95 上限。
        require_positive_depth: 是否要求三角化点位于每个可见相机前方。
        max_error_examples: 报告中最多保留的离群观测样例数，防止报告无限增长。

    Returns:
        时间同步、覆盖率、总体/逐相机重投影统计和错误样例。缺少标定、匹配点或
        足够三角化结果时返回 ``checkable=False``，不输出伪造的对齐通过结论。

    Notes:
        ``image_points[camera]`` 的第 i 行必须表示同一空间特征；不可见点用成对
        ``[NaN, NaN]`` 表示。至少两个视角可见时才参与 DLT 三角化。
    """
    # 缺关键证据属于数据不可检测，而不是参数错误；统一报告便于批量统计覆盖率。
    if projection_matrices is None:
        return _unavailable("projection_matrices_missing")
    if image_points is None:
        return _unavailable("matched_image_points_missing", len(projection_matrices))

    camera_names = sorted(projection_matrices)
    if len(camera_names) < 2:
        return _unavailable("at_least_two_cameras_required", len(camera_names))
    if set(image_points) != set(camera_names):
        raise ValueError("projection_matrices 与 image_points 的相机集合必须完全一致")
    if not isinstance(max_sync_delta_ns, int) or max_sync_delta_ns < 0:
        raise ValueError("max_sync_delta_ns 必须是非负整数纳秒")
    if min_correspondences < 1 or max_error_examples < 0:
        raise ValueError("min_correspondences 必须 >= 1，max_error_examples 必须 >= 0")
    for name, value in (("min_coverage_ratio", min_coverage_ratio), ("min_inlier_ratio", min_inlier_ratio)):
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} 必须是 [0, 1] 内的有限数值")
    for name, value in (
        ("reprojection_inlier_threshold_px", reprojection_inlier_threshold_px),
        ("max_median_error_px", max_median_error_px),
        ("max_p95_error_px", max_p95_error_px),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} 必须是正有限数值")
    if max_p95_error_px < max_median_error_px:
        raise ValueError("max_p95_error_px 不能小于 max_median_error_px")

    matrices: dict[str, np.ndarray] = {}
    observations: dict[str, np.ndarray] = {}
    point_count: int | None = None
    # 相机名排序保证逐相机结果、方程构造与错误样例在重复运行中顺序稳定。
    for camera in camera_names:
        matrix = np.asarray(projection_matrices[camera], dtype=np.float64)
        if matrix.shape != (3, 4) or not np.all(np.isfinite(matrix)):
            raise ValueError(f"相机 {camera} 的投影矩阵必须是有限 3×4 矩阵")
        if np.linalg.matrix_rank(matrix) < 3:
            raise ValueError(f"相机 {camera} 的投影矩阵秩小于 3")
        matrices[camera] = matrix

        points = np.asarray(image_points[camera], dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(f"相机 {camera} 的 image_points 必须是 N×2 矩阵")
        if point_count is None:
            point_count = len(points)
        elif len(points) != point_count:
            raise ValueError("所有相机的 image_points 行数必须一致")

        # 单个坐标有限、另一个坐标 NaN 通常表示数据损坏；只有成对有限或成对 NaN 合法。
        finite_pairs = np.isfinite(points)
        if np.any(finite_pairs[:, 0] != finite_pairs[:, 1]):
            raise ValueError(f"相机 {camera} 存在只缺失一个坐标分量的匹配点")
        observations[camera] = points

    assert point_count is not None

    # 时间戳是可选证据：提供时必须完整覆盖全部相机，不允许部分相机静默缺失。
    sync_delta_ns = None
    temporal_sync = None
    if camera_timestamps_ns is not None:
        if set(camera_timestamps_ns) != set(camera_names):
            raise ValueError("camera_timestamps_ns 必须覆盖全部且仅覆盖已配置相机")
        timestamp_values = []
        for camera in camera_names:
            value = camera_timestamps_ns[camera]
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"相机 {camera} 的时间戳必须是非负整数纳秒")
            timestamp_values.append(value)
        sync_delta_ns = max(timestamp_values) - min(timestamp_values)
        temporal_sync = sync_delta_ns <= max_sync_delta_ns

    camera_errors: dict[str, list[float]] = {camera: [] for camera in camera_names}
    all_errors: list[float] = []
    triangulated_count = 0
    eligible_count = 0
    error_examples: list[dict[str, Any]] = []

    for point_index in range(point_count):
        visible = [camera for camera in camera_names if np.all(np.isfinite(observations[camera][point_index]))]
        if len(visible) < 2:
            continue
        eligible_count += 1

        # 每个可见相机贡献 u*P3-P1 与 v*P3-P2 两条齐次方程，SVD 最小奇异向量
        # 给出齐次三维点。该实现只依赖 NumPy，适合离线数据质检。
        rows = []
        for camera in visible:
            u, v = observations[camera][point_index]
            matrix = matrices[camera]
            rows.extend((u * matrix[2] - matrix[0], v * matrix[2] - matrix[1]))
        equation = np.asarray(rows, dtype=np.float64)
        if np.linalg.matrix_rank(equation) < 3:
            continue
        _, _, vh = np.linalg.svd(equation)
        homogeneous_point = vh[-1]
        if abs(homogeneous_point[3]) <= np.finfo(np.float64).eps:
            continue
        homogeneous_point = homogeneous_point / homogeneous_point[3]

        projections: list[tuple[str, float]] = []
        valid_point = True
        for camera in visible:
            projected = matrices[camera] @ homogeneous_point
            depth = float(projected[2])
            if abs(depth) <= np.finfo(np.float64).eps or (require_positive_depth and depth <= 0):
                valid_point = False
                break
            pixel = projected[:2] / depth
            error = float(np.linalg.norm(pixel - observations[camera][point_index]))
            projections.append((camera, error))
        if not valid_point:
            continue

        triangulated_count += 1
        for camera, error in projections:
            camera_errors[camera].append(error)
            all_errors.append(error)
            if error > reprojection_inlier_threshold_px and len(error_examples) < max_error_examples:
                error_examples.append(
                    {"point_index": point_index, "camera": camera, "reprojection_error_px": error}
                )

    # coverage 分母使用全部输入对应点，因而也会反映大面积遮挡或匹配缺失。
    coverage_ratio = triangulated_count / point_count if point_count else 0.0
    checkable = triangulated_count >= min_correspondences and bool(all_errors)
    if not checkable:
        report = _unavailable("insufficient_triangulated_correspondences", len(camera_names))
        report.update(
            {
                "input_point_count": point_count,
                "eligible_point_count": eligible_count,
                "triangulated_point_count": triangulated_count,
                "coverage_ratio": round(coverage_ratio, 9),
                "sync_delta_ns": sync_delta_ns,
                "error_examples": error_examples,
            }
        )
        return report

    median_error = float(np.median(all_errors))
    p95_error = float(np.percentile(all_errors, 95))
    inlier_ratio = float(np.mean(np.asarray(all_errors) <= reprojection_inlier_threshold_px))

    per_camera: dict[str, dict[str, Any]] = {}
    camera_alignment_ok = True
    for camera in camera_names:
        errors = camera_errors[camera]
        camera_median = float(np.median(errors)) if errors else None
        camera_p95 = _percentile(errors, 95)
        camera_inlier_ratio = (
            float(np.mean(np.asarray(errors) <= reprojection_inlier_threshold_px)) if errors else None
        )
        aligned = bool(
            len(errors) >= min_correspondences
            and camera_median is not None
            and camera_p95 is not None
            and camera_inlier_ratio is not None
            and camera_median <= max_median_error_px
            and camera_p95 <= max_p95_error_px
            and camera_inlier_ratio >= min_inlier_ratio
        )
        camera_alignment_ok &= aligned
        per_camera[camera] = {
            "observation_count": len(errors),
            "median_reprojection_error_px": camera_median,
            "p95_reprojection_error_px": camera_p95,
            "inlier_ratio": camera_inlier_ratio,
            "aligned": aligned,
        }

    checks = {
        "temporal_sync": temporal_sync,
        "min_coverage_ratio": coverage_ratio >= min_coverage_ratio,
        "max_median_error_px": median_error <= max_median_error_px,
        "max_p95_error_px": p95_error <= max_p95_error_px,
        "min_inlier_ratio": inlier_ratio >= min_inlier_ratio,
        "all_cameras_aligned": camera_alignment_ok,
    }
    # 未提供时间戳时不把 temporal_sync=None 当失败，只依据可用空间证据判断。
    valid = all(value for value in checks.values() if value is not None)
    return {
        "checkable": True,
        "valid": valid,
        "status": "aligned" if valid else "misaligned",
        "severity_level": 0 if valid else 2,
        "severity": "normal" if valid else "serious",
        "camera_count": len(camera_names),
        "camera_names": camera_names,
        "input_point_count": point_count,
        "eligible_point_count": eligible_count,
        "triangulated_point_count": triangulated_count,
        "coverage_ratio": round(coverage_ratio, 9),
        "sync_delta_ns": sync_delta_ns,
        "metrics": {
            "median_reprojection_error_px": median_error,
            "p95_reprojection_error_px": p95_error,
            "inlier_ratio": inlier_ratio,
        },
        "checks": checks,
        "per_camera": per_camera,
        "thresholds": {
            "max_sync_delta_ns": max_sync_delta_ns,
            "min_correspondences": min_correspondences,
            "min_coverage_ratio": min_coverage_ratio,
            "reprojection_inlier_threshold_px": reprojection_inlier_threshold_px,
            "min_inlier_ratio": min_inlier_ratio,
            "max_median_error_px": max_median_error_px,
            "max_p95_error_px": max_p95_error_px,
            "require_positive_depth": require_positive_depth,
        },
        "error_examples": error_examples,
    }


__all__ = ["detect_multiview_alignment"]
