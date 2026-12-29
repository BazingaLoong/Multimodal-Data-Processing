from __future__ import annotations

import csv
import errno
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from .common import detect_mime, sha256_file, sha256_text, text_simhash
from .contracts import OPERATOR_VERSIONS, issue, sort_issues


def _base_result(asset: dict[str, Any], config_hash: str) -> dict[str, Any]:
    source_checksum = asset.get("source_checksum")
    operator_version = OPERATOR_VERSIONS.get(asset["modality"], "p3-invalid-v1.0.0")
    asset_key = sha256_text("|".join((source_checksum or "missing", asset["asset_id"], asset["episode_id"])))
    task_key = sha256_text("|".join((asset_key, config_hash, operator_version)))
    return {
        "schema_version": "p3-clean-v1",
        "asset_id": asset["asset_id"],
        "episode_id": asset["episode_id"],
        "episode_profile": asset.get("episode_profile", "default"),
        "modality": asset["modality"],
        "metadata": asset.get("metadata", {}),
        "status": "queued",
        "source_uri": asset["source_uri"],
        "source_checksum": source_checksum,
        "timebase_status": "present" if asset.get("timestamp_start_ns") is not None else "missing",
        "timestamp_start_ns": asset.get("timestamp_start_ns"),
        "timestamp_end_ns": asset.get("timestamp_end_ns"),
        "clean_uri": None,
        "clean_checksum": None,
        "issues": [],
        "repairs": [],
        "duplicate_of": None,
        "duplicate_group_id": None,
        "duplicate_kind": None,
        "qc": {
            "passed": False,
            "checks": {"file_exists": False, "checksum_matches": False, "format_decodes": False, "schema_valid": False},
            "metrics": {},
            "failures": [],
        },
        "lineage": {
            "cleaner_version": operator_version,
            "config_hash": config_hash,
            "task_key": task_key,
            "attempts": 1,
            "cache_hit": False,
        },
        "structure": {},
        "stage_timings_ms": {},
    }


def process_asset(asset: dict[str, Any], config: dict[str, Any], config_hash: str, work_root: Path) -> dict[str, Any]:
    started = time.monotonic()
    result = _base_result(asset, config_hash)
    path = Path(asset["source_uri"])
    qc = result["qc"]
    issues = result["issues"]
    issues.extend(asset.get("contract_issues", []))
    if asset["modality"] not in OPERATOR_VERSIONS:
        issues.append(issue("MODALITY_INVALID", "fatal", f"不支持的模态: {asset['modality']}"))
        return _finish(result, started)
    if not asset.get("path_safe", True):
        issues.append(issue("PATH_OUT_OF_ROOT", "fatal", "源路径越出 input_root"))
        return _finish(result, started)
    if not path.is_file():
        issues.append(issue("FILE_NOT_FOUND", "fatal", "源文件不存在或不是普通文件"))
        return _finish(result, started)
    qc["checks"]["file_exists"] = True
    if path.stat().st_size <= 0:
        issues.append(issue("FILE_EMPTY", "fatal", "源文件为空"))
        return _finish(result, started)
    actual_checksum = sha256_file(path)
    declared_checksum = asset.get("declared_source_checksum")
    if actual_checksum != asset.get("source_checksum") or (declared_checksum and actual_checksum != declared_checksum):
        issues.append(issue("CHECKSUM_MISMATCH", "fatal", "源文件与输入快照校验和不一致"))
        return _finish(result, started)
    qc["checks"]["checksum_matches"] = True
    qc["metrics"]["size_bytes"] = path.stat().st_size
    candidate_dir = work_root / asset["asset_id"]
    candidate_dir.mkdir(parents=True, exist_ok=True)
    cleaner = {
        "image": _clean_image,
        "audio": _clean_audio,
        "text": _clean_text,
        "sensor_series": _clean_sensor,
    }[asset["modality"]]
    for attempt in range(1, int(config["retry_count"]) + 2):
        result["lineage"]["attempts"] = attempt
        try:
            cleaner(asset, result, config, candidate_dir)
            _post_validate(result)
            break
        except Exception as exc:
            transient = isinstance(exc, subprocess.TimeoutExpired) or (
                isinstance(exc, OSError) and exc.errno in {errno.EAGAIN, errno.EBUSY, errno.EINTR, errno.ETIMEDOUT}
            )
            if transient and attempt <= config["retry_count"]:
                continue
            if asset["modality"] == "image" and "truncated" in str(exc).lower():
                code = "IMAGE_TRUNCATED"
            else:
                code = {
                    "image": "IMAGE_DECODE_FAILURE",
                    "audio": "AUDIO_DECODE_FAILURE",
                    "text": "TEXT_ENCODING_UNKNOWN",
                    "sensor_series": "SENSOR_SCHEMA_INVALID",
                }[asset["modality"]]
            issues.append(issue(code, "fatal", f"{type(exc).__name__}: {exc}"))
            break
    return _finish(result, started)


def _finish(result: dict[str, Any], started: float) -> dict[str, Any]:
    result["issues"] = sort_issues(result["issues"])
    failures = [item["code"] for item in result["issues"] if item["severity"] in {"fatal", "reviewable", "duplicate"}]
    result["qc"]["failures"] = failures
    result["qc"]["passed"] = not failures and all(result["qc"]["checks"].values())
    result["stage_timings_ms"]["C03_C07"] = round((time.monotonic() - started) * 1000, 3)
    return result


def _post_validate(result: dict[str, Any]) -> None:
    candidate_value = result.get("_candidate_path")
    if not candidate_value:
        return
    candidate = Path(candidate_value)
    if not candidate.is_file() or candidate.stat().st_size <= 0:
        raise ValueError("派生文件不存在或为空")
    modality = result["modality"]
    if modality == "image":
        with Image.open(candidate) as image:
            image.load()
    elif modality == "audio":
        if not _probe_audio(candidate).get("has_audio"):
            raise ValueError("派生音频缺少音频流")
    elif modality == "text":
        text = candidate.read_text(encoding="utf-8")
        if any(ord(char) < 32 and char not in "\n\t\r" for char in text):
            raise ValueError("派生文本仍包含非法控制字符")
    else:
        table = pq.read_table(candidate)
        timestamps = np.asarray(table["timestamp_ns"].to_pylist(), dtype=np.int64)
        if len(timestamps) > 1 and np.any(np.diff(timestamps) < 0):
            raise ValueError("派生传感器时间戳倒序")
    if sha256_file(candidate) != result.get("_fingerprint_sha"):
        raise ValueError("派生文件 checksum 不一致")


def _clean_image(asset: dict[str, Any], result: dict[str, Any], config: dict[str, Any], candidate_dir: Path) -> None:
    path = Path(asset["source_uri"])
    params = config["image"]
    mime = detect_mime(path)
    if mime not in params["allowed_mimes"]:
        result["issues"].append(issue("IMAGE_MIME_MISMATCH", "reviewable", f"实际 MIME {mime} 不在允许列表"))
    with Image.open(path) as image:
        width, height = image.size
        if width <= 0 or height <= 0:
            result["issues"].append(issue("IMAGE_ZERO_DIMENSION", "fatal", "图像宽高必须大于零"))
            return
        if width * height > params["max_pixels"]:
            result["issues"].append(issue("IMAGE_RESOURCE_LIMIT", "fatal", "图像像素数超过上限"))
            return
        image.load()
        orientation = int(image.getexif().get(274, 1))
        if orientation != 1:
            result["issues"].append(issue("IMAGE_EXIF_ORIENTATION_PRESENT", "warning", f"EXIF orientation={orientation}"))
        fingerprint = ImageOps.exif_transpose(image).convert("L").resize(
            (params["dhash_size"] + 1, params["dhash_size"]), Image.Resampling.LANCZOS
        )
        array = np.asarray(fingerprint)
        bits = array[:, 1:] > array[:, :-1]
        dhash = int.from_bytes(np.packbits(bits).tobytes(), "big")
    candidate = candidate_dir / path.name
    shutil.copy2(path, candidate)
    result["_candidate_path"] = str(candidate)
    result["_fingerprint_sha"] = sha256_file(candidate)
    result["_dhash"] = dhash
    result["structure"] = {"mime": mime, "width": width, "height": height, "exif_orientation": orientation}
    result["qc"]["checks"].update({"format_decodes": True, "schema_valid": True})
    result["qc"]["metrics"].update({"decoded": True, "width": width, "height": height})


def _probe_audio(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_type,sample_rate,duration,duration_ts:format=duration", "-of", "json", str(path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=60, check=True)
    payload = json.loads(completed.stdout)
    streams = [stream for stream in payload.get("streams", []) if stream.get("codec_type") == "audio"]
    if not streams:
        return {"has_audio": False}
    stream = streams[0]
    duration = float(stream.get("duration") or payload.get("format", {}).get("duration") or 0)
    return {"has_audio": True, "sample_rate": int(stream.get("sample_rate") or 0), "duration_sec": duration}


def _clean_audio(asset: dict[str, Any], result: dict[str, Any], config: dict[str, Any], candidate_dir: Path) -> None:
    path = Path(asset["source_uri"])
    params = config["audio"]
    mime = detect_mime(path)
    if mime not in params["allowed_mimes"]:
        result["issues"].append(issue("MIME_NOT_ALLOWED", "fatal", f"实际 MIME {mime} 不在音频允许列表"))
        return
    probe = _probe_audio(path)
    if not probe.get("has_audio"):
        result["issues"].append(issue("AUDIO_STREAM_MISSING", "fatal", "容器中没有音频流"))
        return
    if probe["sample_rate"] <= 0:
        result["issues"].append(issue("AUDIO_INVALID_SAMPLE_RATE", "fatal", "采样率必须大于零"))
        return
    if probe["duration_sec"] <= 0:
        result["issues"].append(issue("AUDIO_ZERO_SAMPLES", "fatal", "音频没有有效采样"))
        return
    if probe["duration_sec"] > params["max_duration_sec"]:
        result["issues"].append(issue("AUDIO_TOO_LONG", "fatal", "音频时长超过配置上限"))
        return
    segments = asset.get("metadata", {}).get("segments", [])
    starts = [segment.get("start_ns", 0) for segment in segments]
    if (
        asset.get("timestamp_start_ns") is not None
        and asset.get("timestamp_end_ns") is not None
        and asset["timestamp_end_ns"] < asset["timestamp_start_ns"]
    ) or any(segment.get("end_ns", 0) < segment.get("start_ns", 0) for segment in segments) or any(
        right < left for left, right in zip(starts, starts[1:])
    ):
        result["issues"].append(issue("AUDIO_TIMESTAMP_NON_MONOTONIC", "fatal", "音频 segment 时间戳倒序"))
        return
    if asset.get("timestamp_start_ns") is None:
        result["issues"].append(issue("AUDIO_TIMESTAMP_MISSING", "reviewable", "音频缺少采集时间戳"))
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "null", "-"],
        capture_output=True, timeout=120, check=True,
    )
    candidate = candidate_dir / path.name
    shutil.copy2(path, candidate)
    result["_candidate_path"] = str(candidate)
    result["_fingerprint_sha"] = sha256_file(candidate)
    result["structure"] = {"mime": mime, **probe}
    result["qc"]["checks"].update({"format_decodes": True, "schema_valid": True})
    result["qc"]["metrics"].update(probe)


def _clean_text(asset: dict[str, Any], result: dict[str, Any], config: dict[str, Any], candidate_dir: Path) -> None:
    path = Path(asset["source_uri"])
    params = config["text"]
    raw = path.read_bytes()
    selected = None
    decoded = None
    for encoding in params["encodings"]:
        try:
            decoded = raw.decode(encoding)
            selected = encoding
            break
        except UnicodeDecodeError:
            continue
    if decoded is None:
        result["issues"].append(issue("TEXT_ENCODING_UNKNOWN", "fatal", "无法使用配置编码解码文本"))
        return
    if selected.lower() == "gb18030":
        result["issues"].append(issue("TEXT_ENCODING_FALLBACK", "repairable", "使用 GB18030 解码并转写 UTF-8", action="transcoded_utf8", rule_version="text-encoding-v1"))
        result["repairs"].append({"code": "TEXT_TRANSCODE_UTF8", "rule_version": "text-encoding-v1"})
    if raw.startswith((b"\xef\xbb\xbf", b"\xff\xfe", b"\xfe\xff")):
        result["issues"].append(issue("TEXT_BOM_PRESENT", "repairable", "移除文本 BOM", action="removed", rule_version="text-bom-v1"))
        result["repairs"].append({"code": "TEXT_REMOVE_BOM", "rule_version": "text-bom-v1"})
    text = decoded.lstrip("\ufeff")
    controls = [index for index, char in enumerate(text) if ord(char) < 32 and char not in "\n\t\r"]
    if controls and params["remove_control_chars"]:
        result["issues"].append(
            issue("TEXT_INVALID_CONTROL_CHAR", "repairable", f"移除 {len(controls)} 个非法控制字符", location=",".join(map(str, controls[:20])), action="removed", rule_version="text-control-v1")
        )
        result["repairs"].append({"code": "TEXT_REMOVE_CONTROL_CHARS", "rule_version": "text-control-v1", "count": len(controls)})
        text = "".join(char for char in text if ord(char) >= 32 or char in "\n\t\r")
    if params["normalize_line_endings"]:
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        if normalized != text:
            result["repairs"].append({"code": "TEXT_NORMALIZE_LINE_ENDINGS", "rule_version": "text-lines-v1"})
        text = normalized
    if params["collapse_whitespace"]:
        collapsed = re.sub(r"[ \t]+", " ", text)
        if collapsed != text:
            result["repairs"].append({"code": "TEXT_COLLAPSE_WHITESPACE", "rule_version": "text-space-v1"})
        text = collapsed
    if "\ufffd" in text:
        result["issues"].append(issue("TEXT_REPLACEMENT_CHAR", "reviewable", "文本包含 Unicode 替换字符"))
    if len(text) > params["max_chars"]:
        result["issues"].append(issue("TEXT_TOO_LONG", "fatal", "文本长度超过配置上限"))
        return
    if not text:
        result["issues"].append(issue("TEXT_EMPTY", "fatal", "清理后文本为空"))
        return
    candidate = candidate_dir / (path.stem + ".txt")
    candidate.write_text(text, encoding="utf-8")
    result["_candidate_path"] = str(candidate)
    result["_fingerprint_sha"] = sha256_file(candidate)
    result["_simhash"] = text_simhash(text)
    result["structure"] = {"encoding": selected, "characters": len(text)}
    result["qc"]["checks"].update({"format_decodes": True, "schema_valid": True})
    result["qc"]["metrics"].update({"decoded": True, "characters": len(text)})


def _read_sensor(path: Path, profile: dict[str, Any]) -> dict[str, list[Any]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        return {name: [row.get(name) for row in rows] for name in (rows[0].keys() if rows else [])}
    if suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        names = sorted({name for row in rows for name in row})
        return {name: [row.get(name) for row in rows] for name in names}
    if suffix == ".parquet":
        return pq.read_table(path).to_pydict()
    if suffix == ".npy":
        values = np.asarray(np.load(path), dtype=float)
        names = profile["required_columns"] + [name for name in profile["optional_columns"] if name not in profile["required_columns"]]
        if values.ndim != 2 or values.shape[1] != len(names):
            raise ValueError("NPY 列数必须与 profile required+optional 列一致")
        return {name: values[:, index].tolist() for index, name in enumerate(names)}
    raise ValueError(f"不支持的传感器格式: {suffix}")


def _number(value: Any) -> float:
    if value is None or value == "":
        return float("nan")
    return float(value)


def _clean_sensor(asset: dict[str, Any], result: dict[str, Any], config: dict[str, Any], candidate_dir: Path) -> None:
    path = Path(asset["source_uri"])
    params = config["sensor_series"]
    profile_id = asset.get("metadata", {}).get("profile_id")
    profile = params["profiles"].get(profile_id)
    if profile is None:
        result["issues"].append(issue("SENSOR_PROFILE_MISSING", "reviewable", f"未找到 sensor profile: {profile_id}"))
        return
    if path.suffix.lower().lstrip(".") not in params["formats"]:
        result["issues"].append(issue("MIME_NOT_ALLOWED", "fatal", f"不支持的传感器格式: {path.suffix}"))
        return
    columns = _read_sensor(path, profile)
    missing = [name for name in profile["required_columns"] if name not in columns]
    if missing:
        result["issues"].append(issue("SENSOR_REQUIRED_COLUMN_MISSING", "fatal", "缺少必需列: " + ",".join(missing)))
        return
    row_count = len(columns[profile["required_columns"][0]])
    if row_count > params["max_rows"]:
        result["issues"].append(issue("SENSOR_TOO_MANY_ROWS", "fatal", "传感器行数超过上限"))
        return
    units = asset.get("metadata", {}).get("units", {})
    if any(units.get(name) != expected for name, expected in profile["units"].items() if name in columns):
        result["issues"].append(issue("SENSOR_UNIT_MISSING", "reviewable", "单位缺失或与 profile 不一致"))
    numeric: dict[str, list[Any]] = {}
    try:
        numeric["timestamp_ns"] = [int(value) for value in columns["timestamp_ns"]]
        for name, values in columns.items():
            if name != "timestamp_ns":
                numeric[name] = [_number(value) for value in values]
    except (TypeError, ValueError, OverflowError) as exc:
        result["issues"].append(issue("SENSOR_TIMESTAMP_INVALID", "fatal", f"数值字段解析失败: {exc}"))
        return
    timestamps = np.asarray(numeric["timestamp_ns"], dtype=np.int64)
    if len(timestamps) > 1 and np.any(np.diff(timestamps) < 0):
        result["issues"].append(issue("SENSOR_TIMESTAMP_NON_MONOTONIC", "fatal", "时间戳存在倒序"))
        return
    keep = np.ones(row_count, dtype=bool)
    groups: dict[int, list[int]] = {}
    for index, timestamp in enumerate(timestamps.tolist()):
        groups.setdefault(timestamp, []).append(index)
    for timestamp, indices in groups.items():
        if len(indices) < 2:
            continue
        signatures = []
        for index in indices:
            signatures.append(tuple(numeric[name][index] for name in sorted(numeric) if name != "timestamp_ns"))
        equal = all(_rows_equal(signatures[0], item) for item in signatures[1:])
        if equal:
            result["issues"].append(issue("SENSOR_TIMESTAMP_DUPLICATE_IDENTICAL", "repairable", f"时间戳 {timestamp} 重复且内容相同", action="kept_first", rule_version="sensor-duplicate-v1"))
            result["repairs"].append({"code": "SENSOR_DROP_IDENTICAL_DUPLICATE_ROWS", "rule_version": "sensor-duplicate-v1", "count": len(indices) - 1})
            if params["drop_identical_duplicate_rows"]:
                keep[indices[1:]] = False
        else:
            result["issues"].append(issue("SENSOR_TIMESTAMP_DUPLICATE_CONFLICT", "reviewable", f"时间戳 {timestamp} 的重复行值冲突"))
    numeric = {name: [value for value, selected in zip(values, keep.tolist()) if selected] for name, values in numeric.items()}
    timestamps = np.asarray(numeric["timestamp_ns"], dtype=np.int64)
    required_data = [name for name in profile["required_columns"] if name != "timestamp_ns"]
    if any(not math.isfinite(float(value)) for name in required_data for value in numeric[name]):
        result["issues"].append(issue("SENSOR_NONFINITE_REQUIRED", "fatal", "必需字段包含 NaN/Inf"))
        return
    for name in profile["optional_columns"]:
        if name not in numeric:
            continue
        validity = [math.isfinite(float(value)) for value in numeric[name]]
        if not all(validity):
            result["issues"].append(issue("SENSOR_NONFINITE_OPTIONAL", "repairable", f"可选字段 {name} 包含 NaN/Inf", action="set_null", rule_version="sensor-nonfinite-v1"))
            result["repairs"].append({"code": "SENSOR_NULL_OPTIONAL_NONFINITE", "rule_version": "sensor-nonfinite-v1", "column": name})
            if params["set_optional_nonfinite_to_null"]:
                numeric[name] = [value if valid else None for value, valid in zip(numeric[name], validity)]
                numeric[f"{name}_valid"] = validity
    for name, limits in profile.get("physical_limits", {}).items():
        if name in numeric and any(value is not None and math.isfinite(float(value)) and not limits[0] <= float(value) <= limits[1] for value in numeric[name]):
            result["issues"].append(issue("SENSOR_PHYSICAL_LIMIT", "reviewable", f"字段 {name} 超出物理范围"))
    expected_interval = 1e9 / float(profile["expected_rate_hz"])
    gaps = np.diff(timestamps) > expected_interval * params["max_gap_factor"] if len(timestamps) > 1 else np.array([], dtype=bool)
    numeric["gap_before"] = [False] + gaps.tolist()
    if np.any(gaps):
        result["issues"].append(issue("SENSOR_GAP", "warning", f"检测到 {int(np.sum(gaps))} 个采样间隔缺口"))
    candidate = candidate_dir / (path.stem + ".parquet")
    table = pa.table(numeric)
    pq.write_table(table, candidate, compression="zstd")
    schema_text = str(table.schema)
    result["_candidate_path"] = str(candidate)
    result["_fingerprint_sha"] = sha256_file(candidate)
    result["_schema_hash"] = sha256_text(schema_text)
    result["structure"] = {"format": path.suffix.lower().lstrip("."), "rows": table.num_rows, "columns": table.column_names, "profile_id": profile_id}
    result["qc"]["checks"].update({"format_decodes": True, "schema_valid": True})
    result["qc"]["metrics"].update({"rows": table.num_rows, "columns": len(table.column_names), "interpolated_rows": 0})


def _rows_equal(left: tuple[Any, ...], right: tuple[Any, ...]) -> bool:
    return all((math.isnan(float(a)) and math.isnan(float(b))) if _is_nan(a) and _is_nan(b) else a == b for a, b in zip(left, right))


def _is_nan(value: Any) -> bool:
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return False
