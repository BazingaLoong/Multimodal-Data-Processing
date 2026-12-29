from __future__ import annotations

import copy
import json
from numbers import Real
from pathlib import Path
from typing import Any


def _read_defaults() -> dict[str, Any]:
    with Path(__file__).with_name("defaults.json").open(encoding="utf-8") as handle:
        return json.load(handle)


def merge_config(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config = _read_defaults()
    if path:
        with Path(path).open(encoding="utf-8") as handle:
            user_config = json.load(handle)
        config = merge_config(config, user_config)
    return config


def _parse_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        if raw.lower() in {"true", "false"}:
            return raw.lower() == "true"
        return raw


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    result = copy.deepcopy(config)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"参数覆盖必须使用 key=value 格式: {item}")
        dotted, raw = item.split("=", 1)
        keys = dotted.split(".")
        cursor = result
        for key in keys[:-1]:
            if not isinstance(cursor.get(key), dict):
                cursor[key] = {}
            cursor = cursor[key]
        cursor[keys[-1]] = _parse_value(raw)
    return result


def validate_config(config: dict[str, Any]) -> None:
    errors = []
    pipeline = config.get("pipeline", {})
    retries = pipeline.get("retry_count")
    if not isinstance(retries, int) or retries < 0:
        errors.append("pipeline.retry_count 必须是 >=0 的整数")
    if pipeline.get("on_error") not in {"quarantine", "drop"}:
        errors.append("pipeline.on_error 必须是 quarantine 或 drop")
    rate = pipeline.get("max_quality_failure_rate")
    if not isinstance(rate, Real) or not 0 <= rate <= 1:
        errors.append("pipeline.max_quality_failure_rate 必须在 [0, 1]")
    stages = pipeline.get("stages", [])
    allowed_stages = {"clean", "quality", "postprocess", "annotate", "align", "export"}
    if not isinstance(stages, list) or any(stage not in allowed_stages for stage in stages):
        errors.append("pipeline.stages 只能包含 clean/quality/postprocess/annotate/align/export")
    if config.get("export", {}).get("format") != "jsonl":
        errors.append("export.format 当前只支持 jsonl")
    if config.get("annotation", {}).get("command_timeout_sec", 0) <= 0:
        errors.append("annotation.command_timeout_sec 必须 >0")

    alignment = config.get("alignment", {})
    if not isinstance(alignment.get("target_hz"), Real) or alignment.get("target_hz", 0) <= 0:
        errors.append("alignment.target_hz 必须是 >0 的数值")
    for key in ("max_time_delta_ms", "max_hold_ms"):
        value = alignment.get(key)
        if not isinstance(value, Real) or value < 0:
            errors.append(f"alignment.{key} 必须是 >=0 的数值")
    required = alignment.get("required_modalities")
    supported_modalities = {"image", "video", "audio", "pointcloud", "text", "sensor", "trajectory"}
    if not isinstance(required, list) or any(not isinstance(item, str) or item not in supported_modalities for item in required):
        errors.append("alignment.required_modalities 必须是受支持模态名称组成的数组")

    postprocess = config.get("postprocessing", {}).get("trajectory", {})
    action_indices = postprocess.get("action_indices")
    if (
        not isinstance(action_indices, list)
        or any(not isinstance(index, int) or isinstance(index, bool) or index < 0 for index in action_indices)
        or len(action_indices) != len(set(action_indices))
    ):
        errors.append("postprocessing.trajectory.action_indices 必须是不重复的非负整数数组")
    channel_names = postprocess.get("channel_names")
    if not isinstance(channel_names, list) or any(not isinstance(name, str) or not name for name in channel_names):
        errors.append("postprocessing.trajectory.channel_names 必须是非空字符串数组")
    elif channel_names and isinstance(action_indices, list) and len(channel_names) != len(action_indices):
        errors.append("postprocessing.trajectory.channel_names 必须与 action_indices 等长")
    for key in ("continuous_indices", "discrete_indices"):
        values = postprocess.get(key)
        if (
            not isinstance(values, list)
            or any(not isinstance(index, int) or isinstance(index, bool) or index < 0 for index in values)
            or len(values) != len(set(values))
        ):
            errors.append(f"postprocessing.trajectory.{key} 必须是不重复的非负整数数组")
        elif isinstance(action_indices, list) and any(index >= len(action_indices) for index in values):
            errors.append(f"postprocessing.trajectory.{key} 必须是动作子矩阵内的索引")
    continuous_indices = postprocess.get("continuous_indices")
    discrete_indices = postprocess.get("discrete_indices")
    if (
        isinstance(continuous_indices, list)
        and isinstance(discrete_indices, list)
        and set(continuous_indices) & set(discrete_indices)
    ):
        errors.append("postprocessing.trajectory 连续与离散动作索引不得重叠")
    if postprocess.get("action_mode") not in {"position", "velocity", "torque", "generic"}:
        errors.append("postprocessing.trajectory.action_mode 必须是 position/velocity/torque/generic")
    for key in ("warning_ratio", "smoothing_alpha"):
        value = postprocess.get(key)
        if not isinstance(value, Real) or isinstance(value, bool) or not 0 < value <= 1:
            errors.append(f"postprocessing.trajectory.{key} 必须在 (0, 1] 内")
    critical_ratio = postprocess.get("critical_ratio")
    if not isinstance(critical_ratio, Real) or isinstance(critical_ratio, bool) or critical_ratio <= 1:
        errors.append("postprocessing.trajectory.critical_ratio 必须 > 1")
    for key in ("min_consecutive_samples", "reject_level", "minimum_event_level"):
        value = postprocess.get(key)
        valid = isinstance(value, int) and not isinstance(value, bool)
        if key == "min_consecutive_samples":
            valid = valid and value >= 1
        else:
            valid = valid and value in ({1, 2, 3} if key == "reject_level" else {0, 1, 2, 3})
        if not valid:
            errors.append(f"postprocessing.trajectory.{key} 配置无效")
    for key in ("padding_before_ms", "padding_after_ms", "min_valid_duration_sec"):
        value = postprocess.get(key)
        if not isinstance(value, Real) or isinstance(value, bool) or value < 0:
            errors.append(f"postprocessing.trajectory.{key} 必须是非负数")
    for key in (
        "step_limits",
        "first_derivative_limits",
        "second_derivative_limits",
        "third_derivative_limits",
        "max_smoothing_deviation",
    ):
        value = postprocess.get(key)
        values = value if isinstance(value, list) else [value]
        if value is not None and (
            not values
            or any(not isinstance(item, Real) or isinstance(item, bool) or item <= 0 for item in values)
        ):
            errors.append(f"postprocessing.trajectory.{key} 必须为 null、正数或正数数组")

    params = config.get("parameters", {})
    for modality, minimum_keys in {
        "image": ("min_width", "min_height", "min_sharpness", "min_contrast"),
        "video": ("min_duration_sec", "min_width", "min_height"),
        "audio": ("target_sample_rate", "min_duration_sec", "max_clipping_ratio", "max_silence_ratio", "silence_threshold"),
        "pointcloud": ("min_points", "min_finite_ratio", "min_extent_m"),
        "text": ("min_chars", "min_unique_token_ratio"),
        "sensor": ("min_samples", "max_nonfinite_ratio", "max_duplicate_timestamp_ratio", "max_interval_jitter_ms"),
        "trajectory": ("min_points", "max_step_m", "min_duration_sec"),
    }.items():
        values = params.get(modality, {})
        for key in minimum_keys:
            value = values.get(key)
            if not isinstance(value, Real) or value < 0:
                errors.append(f"parameters.{modality}.{key} 必须是 >=0 的数值")
    if params["image"]["max_width"] < params["image"]["min_width"] or params["image"]["max_height"] < params["image"]["min_height"]:
        errors.append("图像 max_width/max_height 不得小于 min_width/min_height")
    if params["text"]["max_chars"] < params["text"]["min_chars"]:
        errors.append("文本 max_chars 不得小于 min_chars")
    if params["pointcloud"]["max_extent_m"] < params["pointcloud"]["min_extent_m"]:
        errors.append("点云 max_extent_m 不得小于 min_extent_m")
    for modality, key in (
        ("pointcloud", "min_finite_ratio"),
        ("text", "min_unique_token_ratio"),
        ("text", "max_replacement_char_ratio"),
        ("audio", "max_clipping_ratio"),
        ("audio", "max_silence_ratio"),
        ("audio", "silence_threshold"),
        ("sensor", "max_nonfinite_ratio"),
        ("sensor", "max_duplicate_timestamp_ratio"),
    ):
        value = params.get(modality, {}).get(key)
        if value is not None and not 0 <= value <= 1:
            errors.append(f"parameters.{modality}.{key} 必须在 [0, 1]")
    if errors:
        raise ValueError("配置校验失败: " + "; ".join(errors))
