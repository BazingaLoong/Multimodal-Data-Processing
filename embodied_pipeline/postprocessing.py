"""轨迹后处理算子编排。

本模块只连接已实现的动作突变检测、无效片段裁剪和动作平滑算法。动作列必须由
配置显式给出；未声明时保留原轨迹并报告不可执行，避免把时间、状态或奖励列误当
成机器人动作。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .algorithms.action_discontinuity import detect_action_discontinuities
from .algorithms.action_smoothing import smooth_actions_ema
from .algorithms.invalid_segment_crop import build_valid_segments
from .operators import OperatorMissing, sha256_file


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_json_value(value), ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _postcheck_segments(
    timestamps_ns: np.ndarray,
    actions: np.ndarray,
    segment_ids: np.ndarray,
    detector_options: dict[str, Any],
) -> dict[str, Any]:
    reports = []
    for segment_id in np.unique(segment_ids[segment_ids >= 0]):
        indices = np.flatnonzero(segment_ids == segment_id)
        report = detect_action_discontinuities(
            timestamps_ns[indices],
            actions[indices],
            **detector_options,
        )
        reports.append(
            {
                "segment_id": int(segment_id),
                "sample_count": len(indices),
                "valid": report["valid"],
                "severity": report["severity"],
                "event_count": report["event_count"],
                "peak_ratios": report["peak_ratios"],
            }
        )
    return {
        "valid": all(report["valid"] for report in reports),
        "segment_count": len(reports),
        "event_count": sum(report["event_count"] for report in reports),
        "segments": reports,
    }


def postprocess_trajectory_asset(
    asset: dict[str, Any],
    output_root: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """对一个已清洗轨迹执行检测、裁剪、分段 EMA 与后置复检。"""
    operator = config["operators"]["postprocess"].get("trajectory")
    if operator != "trajectory_postprocess_v1":
        raise OperatorMissing(f"未知轨迹后处理算子: {operator}")

    result = dict(asset)
    params = config["postprocessing"]["trajectory"]
    action_indices = list(params["action_indices"])
    if not action_indices:
        result["postprocess"] = {
            "operator": operator,
            "status": "skipped",
            "checkable": False,
            "reason": "action_indices_not_configured",
        }
        return result

    source = Path(asset["clean_path"])
    payload = json.loads(source.read_text(encoding="utf-8"))
    samples = np.asarray(payload.get("samples"), dtype=np.float64)
    raw_timestamps = payload.get("timestamps")
    if raw_timestamps is None:
        result["postprocess"] = {
            "operator": operator,
            "status": "skipped",
            "checkable": False,
            "reason": "timestamps_missing",
        }
        return result
    timestamps_sec = np.asarray(raw_timestamps, dtype=np.float64)
    if samples.ndim != 2 or timestamps_sec.shape != (len(samples),):
        raise ValueError("轨迹 samples 必须为 N×D，timestamps 必须与其等长")
    if not np.all(np.isfinite(samples)) or not np.all(np.isfinite(timestamps_sec)):
        raise ValueError("轨迹后处理输入包含 NaN 或 Inf")
    if any(index >= samples.shape[1] for index in action_indices):
        raise ValueError(f"action_indices 越界，轨迹维度为 {samples.shape[1]}")
    timestamps_ns = np.rint(timestamps_sec * 1e9).astype(np.int64)
    actions = samples[:, action_indices]
    channel_names = params["channel_names"] or [f"action_{index}" for index in action_indices]
    detector_options = {
        "channel_names": channel_names,
        "action_mode": params["action_mode"],
        "continuous_indices": params["continuous_indices"],
        "step_limits": params["step_limits"],
        "first_derivative_limits": params["first_derivative_limits"],
        "second_derivative_limits": params["second_derivative_limits"],
        "third_derivative_limits": params["third_derivative_limits"],
        "warning_ratio": float(params["warning_ratio"]),
        "critical_ratio": float(params["critical_ratio"]),
        "min_consecutive_samples": int(params["min_consecutive_samples"]),
        "reject_level": int(params["reject_level"]),
    }

    safety = detect_action_discontinuities(timestamps_ns, actions, **detector_options)
    crop = build_valid_segments(
        timestamps_ns,
        safety["events"],
        minimum_event_level=int(params["minimum_event_level"]),
        padding_before_ns=int(round(float(params["padding_before_ms"]) * 1e6)),
        padding_after_ns=int(round(float(params["padding_after_ms"]) * 1e6)),
        min_valid_duration_sec=float(params["min_valid_duration_sec"]),
    )
    smooth = smooth_actions_ema(
        actions,
        alpha=float(params["smoothing_alpha"]),
        segment_ids=crop["segment_ids"],
        continuous_indices=params["continuous_indices"],
        discrete_indices=params["discrete_indices"],
        max_deviation=params["max_smoothing_deviation"],
    )
    postcheck = _postcheck_segments(
        timestamps_ns,
        smooth["actions"],
        crop["segment_ids"],
        detector_options,
    )
    valid = crop["valid"] and smooth["valid"] and postcheck["valid"]
    report = {
        "operator": operator,
        "status": "completed" if valid else "failed",
        "checkable": safety["checkable"],
        "action_indices": action_indices,
        "channel_names": channel_names,
        "safety": safety,
        "crop": crop,
        "smoothing": {
            key: value
            for key, value in smooth.items()
            if key != "actions"
        },
        "postcheck": postcheck,
    }
    result["postprocess"] = _json_value(report)
    if not valid:
        result["status"] = "rejected_postprocess"
        result["postprocess_error"] = "trajectory_postprocess_check_failed"
        return result

    valid_mask = crop["valid_mask"]
    derived_samples = samples.copy()
    derived_samples[:, action_indices] = smooth["actions"]
    derived_payload = {
        **payload,
        "timestamps": timestamps_sec[valid_mask].tolist(),
        "samples": derived_samples[valid_mask].tolist(),
        "source_indices": np.flatnonzero(valid_mask).tolist(),
        "segment_ids": crop["segment_ids"][valid_mask].tolist(),
        "smoothed_mask": smooth["smoothed_mask"][valid_mask].tolist(),
        "postprocessing": {
            "operator": operator,
            "action_indices": action_indices,
            "cropped_sample_count": crop["cropped_sample_count"],
            "smoothing_alpha": float(params["smoothing_alpha"]),
        },
    }
    destination = output_root / asset["asset_id"] / "trajectory.json"
    _write_json(destination, derived_payload)

    lineage = dict(asset.get("lineage", {}))
    operator_chain = list(lineage.get("operator_chain", []))
    if not operator_chain and lineage.get("operator"):
        operator_chain.append(lineage["operator"])
    operator_chain.append(operator)
    lineage.update(
        {
            "parent_derived_sha256": lineage.get("derived_sha256"),
            "operator_chain": operator_chain,
            "postprocess_parameters": params,
            "derived_sha256": sha256_file(destination),
        }
    )
    result["clean_path"] = str(destination)
    result["lineage"] = lineage
    result["metadata"] = {
        **asset.get("metadata", {}),
        "point_count": int(np.count_nonzero(valid_mask)),
        "source_point_count": len(samples),
        "postprocess_cropped_ratio": crop["cropped_ratio"],
    }
    return result


__all__ = ["postprocess_trajectory_asset"]
