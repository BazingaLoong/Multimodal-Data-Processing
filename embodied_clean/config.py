from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from .contracts import MODALITIES
from .errors import ConfigError


def _defaults() -> dict[str, Any]:
    return json.loads(Path(__file__).with_name("defaults.json").read_text(encoding="utf-8"))


def _reject_unknown(raw: dict[str, Any], template: dict[str, Any], prefix: str = "") -> None:
    dynamic = {"episode_profiles", "sensor_series.profiles", "units", "physical_limits"}
    for key, value in raw.items():
        dotted = f"{prefix}.{key}" if prefix else key
        if key not in template:
            raise ConfigError(f"未知配置字段: {dotted}")
        if isinstance(value, dict) and isinstance(template[key], dict):
            if dotted in dynamic or dotted.endswith(".units") or dotted.endswith(".physical_limits"):
                if dotted == "episode_profiles":
                    child_template = {"required": [], "optional": []}
                elif dotted == "sensor_series.profiles":
                    child_template = {
                        "required_columns": [], "optional_columns": [], "units": {},
                        "expected_rate_hz": 0, "physical_limits": {},
                    }
                elif dotted.endswith(".units") or dotted.endswith(".physical_limits"):
                    continue
                else:
                    continue
                for child_key, child in value.items():
                    if not isinstance(child, dict):
                        raise ConfigError(f"{dotted}.{child_key} 必须是对象")
                    _reject_unknown(child, child_template, f"{dotted}.{child_key}")
            else:
                _reject_unknown(value, template[key], dotted)


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    *,
    require_paths: bool = True,
) -> dict[str, Any]:
    defaults = _defaults()
    raw: dict[str, Any] = {}
    if path:
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"配置文件读取失败: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigError("配置根节点必须是 JSON 对象")
        _reject_unknown(raw, defaults)
    config = _merge(defaults, raw)
    if overrides:
        config.update({key: value for key, value in overrides.items() if value is not None})
    validate_config(config, require_paths=require_paths)
    return config


def validate_config(config: dict[str, Any], *, require_paths: bool = True) -> None:
    errors = []
    if config.get("schema_version") != "p3-config-v1":
        errors.append("schema_version 必须是 p3-config-v1")
    if config.get("mode") != "clean":
        errors.append("mode 必须是 clean")
    if config.get("on_error") not in {"quarantine", "drop"}:
        errors.append("on_error 只能是 quarantine 或 drop")
    if not isinstance(config.get("retry_count"), int) or not 0 <= config["retry_count"] <= 3:
        errors.append("retry_count 必须是 0–3 的整数")
    if not isinstance(config.get("workers"), int) or not 1 <= config["workers"] <= 64:
        errors.append("workers 必须是 1–64 的整数")
    if require_paths:
        for key in ("input_root", "output_root"):
            if not isinstance(config.get(key), str) or not config[key]:
                errors.append(f"{key} 必填")
    for key, value in config["batch"].items():
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1:
            errors.append(f"batch.{key} 必须在 [0,1]")
    for name, profile in config["episode_profiles"].items():
        required = profile.get("required")
        optional = profile.get("optional")
        if not isinstance(required, list) or not 1 <= len(required) <= 4 or any(item not in MODALITIES for item in required):
            errors.append(f"episode_profiles.{name}.required 必须包含 1–4 个合法模态")
        if not isinstance(optional, list) or any(item not in MODALITIES for item in optional):
            errors.append(f"episode_profiles.{name}.optional 必须是合法模态数组")
        if isinstance(required, list) and isinstance(optional, list) and set(required) & set(optional):
            errors.append(f"episode_profiles.{name} 的 required/optional 不得重叠")
    image = config["image"]
    if not isinstance(image["max_pixels"], int) or not 1_000_000 <= image["max_pixels"] <= 1_000_000_000:
        errors.append("image.max_pixels 必须在 [1e6,1e9]")
    if not isinstance(image["dhash_size"], int) or not 8 <= image["dhash_size"] <= 16:
        errors.append("image.dhash_size 必须在 [8,16]")
    if not isinstance(image["near_duplicate_distance"], int) or not 0 <= image["near_duplicate_distance"] <= 8:
        errors.append("image.near_duplicate_distance 必须在 [0,8]")
    if not 60 <= config["audio"]["max_duration_sec"] <= 86400:
        errors.append("audio.max_duration_sec 必须在 [60,86400]")
    text = config["text"]
    if not 1000 <= text["max_chars"] <= 10_000_000:
        errors.append("text.max_chars 必须在 [1000,10000000]")
    if not 0.8 <= text["near_duplicate_threshold"] <= 0.99:
        errors.append("text.near_duplicate_threshold 必须在 [0.8,0.99]")
    if text["text_near_duplicate_action"] not in {"warning", "quarantine"}:
        errors.append("text.text_near_duplicate_action 必须是 warning 或 quarantine")
    sensor = config["sensor_series"]
    if sensor["silent_interpolation"] is not False:
        errors.append("sensor_series.silent_interpolation 固定为 false")
    if not 10_000 <= sensor["max_rows"] <= 50_000_000:
        errors.append("sensor_series.max_rows 必须在 [10000,50000000]")
    if not 1.1 <= sensor["max_gap_factor"] <= 10:
        errors.append("sensor_series.max_gap_factor 必须在 [1.1,10]")
    for name, profile in sensor["profiles"].items():
        if "timestamp_ns" not in profile.get("required_columns", []):
            errors.append(f"sensor_series.profiles.{name}.required_columns 必须包含 timestamp_ns")
        if not profile.get("units") or profile.get("expected_rate_hz", 0) <= 0:
            errors.append(f"sensor_series.profiles.{name} 缺少 units 或合法 expected_rate_hz")
    dedup = config["deduplication"]
    if dedup["audio_fingerprint"] is not False:
        errors.append("deduplication.audio_fingerprint 固定为 false")
    if dedup["delete_duplicate_raw_asset"] is not False:
        errors.append("deduplication.delete_duplicate_raw_asset 固定为 false")
    if errors:
        raise ConfigError("配置校验失败: " + "; ".join(errors))


def config_hash(config: dict[str, Any]) -> str:
    normalized = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()
