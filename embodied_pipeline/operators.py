from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import subprocess
import unicodedata
import wave
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageOps

from .algorithms.invalid_image_filter import analyze_image_usability


MODALITIES = ("image", "video", "audio", "pointcloud", "text", "sensor", "trajectory")
BUILTIN_OPERATORS = {
    "clean": {
        "image_v1",
        "video_probe_v1",
        "audio_pcm_v1",
        "pointcloud_array_v1",
        "text_utf8_v1",
        "sensor_array_v1",
        "trajectory_array_v1",
    },
    "quality": {
        "image_quality_v1",
        "video_quality_v1",
        "audio_quality_v1",
        "pointcloud_quality_v1",
        "text_quality_v1",
        "sensor_quality_v1",
        "trajectory_quality_v1",
    },
    "postprocess": {"trajectory_postprocess_v1"},
    "annotate": {"rule_v1"},
}


class OperatorMissing(RuntimeError):
    pass


def classify_file(path: Path, extensions: dict[str, list[str]]) -> str | None:
    lower_name = path.name.lower()
    for modality, suffixes in extensions.items():
        if any(lower_name.endswith(suffix.lower()) for suffix in suffixes):
            return modality
    return None


def _safe_record_id(value: str) -> str:
    value = value.strip("/.\\") or "root"
    return re.sub(r"[^\w.-]+", "_", value)


def discover_records(input_dir: Path, config: dict[str, Any]) -> list[dict[str, Any]]:
    manifest_path = input_dir / "manifest.jsonl"
    if manifest_path.is_file():
        return _records_from_manifest(input_dir, manifest_path)

    groups: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file() or any(part.startswith(".") for part in path.relative_to(input_dir).parts):
            continue
        modality = classify_file(path, config["discovery"]["extensions"])
        if modality is None:
            continue
        group = path.parent.relative_to(input_dir).as_posix()
        if config["dataset"]["group_by"] == "file":
            stem = path.name
            for suffix in config["discovery"]["extensions"][modality]:
                if stem.lower().endswith(suffix.lower()):
                    stem = stem[: -len(suffix)]
                    break
            group = (path.parent.relative_to(input_dir) / stem).as_posix()
        groups.setdefault(group, []).append(_make_asset(modality, path))

    return [
        {"record_id": _safe_record_id(group), "source": group, "assets": assets}
        for group, assets in sorted(groups.items())
    ]


def _make_asset(
    modality: str,
    path: Path,
    asset_id: str | None = None,
    attributes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    digest = hashlib.sha1(str(path).encode()).hexdigest()[:8]
    asset = {
        "asset_id": asset_id or f"{modality}_{digest}",
        "modality": modality,
        "source_path": str(path),
        "status": "pending",
    }
    asset.update(attributes or {})
    return asset


def _records_from_manifest(input_dir: Path, manifest_path: Path) -> list[dict[str, Any]]:
    records = []
    with manifest_path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            raw = json.loads(line)
            record_id = _safe_record_id(str(raw.get("record_id", f"record_{line_no}")))
            assets = []
            for modality, paths in raw.get("modalities", {}).items():
                if modality not in MODALITIES:
                    continue
                for index, raw_asset in enumerate(paths if isinstance(paths, list) else [paths]):
                    if isinstance(raw_asset, str):
                        raw_path, attributes = raw_asset, {}
                    elif isinstance(raw_asset, dict) and isinstance(raw_asset.get("path"), str):
                        raw_path = raw_asset["path"]
                        attributes = {
                            key: raw_asset[key]
                            for key in ("timestamp_start_ns", "timestamp_end_ns", "timebase", "frame_id", "sensor_metadata")
                            if key in raw_asset
                        }
                    else:
                        raise ValueError(f"manifest 第 {line_no} 行的 {modality} 资产必须是路径或含 path 的对象")
                    for key in ("timestamp_start_ns", "timestamp_end_ns"):
                        if key in attributes and (not isinstance(attributes[key], int) or attributes[key] < 0):
                            raise ValueError(f"manifest 第 {line_no} 行的 {key} 必须是非负整数纳秒")
                    if attributes.get("timestamp_end_ns", 0) < attributes.get("timestamp_start_ns", 0):
                        raise ValueError(f"manifest 第 {line_no} 行的 timestamp_end_ns 不得早于 timestamp_start_ns")
                    path = (input_dir / raw_path).resolve()
                    try:
                        path.relative_to(input_dir.resolve())
                    except ValueError as exc:
                        raise ValueError(f"manifest 资产路径越出输入目录: {raw_path}") from exc
                    assets.append(_make_asset(modality, path, f"{record_id}_{modality}_{index}", attributes))
            episode_fields = {
                key: raw[key]
                for key in ("robot_id", "embodiment_type", "task_instruction", "start_time_ns", "timebase")
                if key in raw
            }
            records.append({"record_id": record_id, "source": "manifest.jsonl", "assets": assets, **episode_fields})
    return records


def validate_operators(
    config: dict[str, Any],
    stages: list[str] | None = None,
    modalities: list[str] | None = None,
) -> list[str]:
    missing = []
    for stage, available in BUILTIN_OPERATORS.items():
        if stages is not None and stage not in stages:
            continue
        for modality, operator in config["operators"][stage].items():
            if modalities is not None and modality not in modalities:
                continue
            if stage == "annotate" and operator == "command_v1":
                if not config["annotation"]["commands"].get(modality):
                    missing.append(f"operators.annotate.{modality}=command_v1 (未配置 annotation.commands.{modality})")
            elif operator not in available:
                missing.append(f"operators.{stage}.{modality}={operator}")
    if {"clean", "quality"} & set(stages or []) and "video" in (modalities or []) and not shutil.which("ffprobe"):
        missing.append("本机缺少 ffprobe，无法执行视频算子")
    if {"clean", "quality"} & set(stages or []) and "audio" in (modalities or []):
        if not shutil.which("ffmpeg"):
            missing.append("本机缺少 ffmpeg，无法生成标准音频")
        if not shutil.which("ffprobe"):
            missing.append("本机缺少 ffprobe，无法读取音频元数据")
    return missing


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _image_dhash(image: Image.Image) -> str:
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    values = np.asarray(gray)
    bits = values[:, 1:] > values[:, :-1]
    return "".join(f"{int(value):08x}" for value in np.packbits(bits).tolist())


def _hamming_distance(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def clean_asset(asset: dict[str, Any], output_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    operator = config["operators"]["clean"][asset["modality"]]
    source = Path(asset["source_path"])
    if not source.is_file():
        raise FileNotFoundError(f"输入文件不存在: {source}")
    asset_dir = output_dir / asset["asset_id"]
    asset_dir.mkdir(parents=True, exist_ok=True)
    if operator == "image_v1":
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened)
            if image.mode in {"RGBA", "LA"}:
                rgba = image.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                image = Image.alpha_composite(background, rgba).convert("RGB")
            else:
                image = image.convert("RGB")
            image.load()
            cleaned = asset_dir / "image.png"
            image.save(cleaned, format="PNG", optimize=True)
            metadata = {
                "width": image.width,
                "height": image.height,
                "dhash": _image_dhash(image),
            }
    elif operator == "text_utf8_v1":
        raw = source.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
            encoding = "utf-8"
        except UnicodeDecodeError:
            text = raw.decode("gb18030")
            encoding = "gb18030"
        text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
        text = "\n".join(line.rstrip() for line in text.split("\n")).strip()
        cleaned = asset_dir / "text.txt"
        cleaned.write_text(text + "\n", encoding="utf-8")
        metadata = {
            "source_encoding": encoding,
            "characters": len(text),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
    elif operator == "video_probe_v1":
        probe = ffprobe(source)
        cleaned = asset_dir / f"video{source.suffix.lower()}"
        shutil.copy2(source, cleaned)
        metadata = probe
    elif operator == "audio_pcm_v1":
        source_audio = probe_audio(source)
        cleaned = asset_dir / "audio.wav"
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(source),
            "-ac",
            "1",
            "-ar",
            str(config["parameters"]["audio"]["target_sample_rate"]),
            "-c:a",
            "pcm_s16le",
            str(cleaned),
        ]
        try:
            subprocess.run(command, capture_output=True, text=True, timeout=60, check=True)
        except FileNotFoundError as exc:
            raise OperatorMissing("音频标准化需要本机 ffmpeg") from exc
        metadata = {"source": source_audio, **probe_audio(cleaned)}
    elif operator == "pointcloud_array_v1":
        points = load_pointcloud(source)
        points = points[np.all(np.isfinite(points), axis=1)]
        cleaned = asset_dir / "pointcloud.npz"
        np.savez_compressed(cleaned, points=points.astype(np.float32))
        metadata = {"point_count": int(points.shape[0]), "dimensions": int(points.shape[1])}
    elif operator == "trajectory_array_v1":
        samples, timestamps = load_trajectory(source)
        valid = np.all(np.isfinite(samples), axis=1)
        if timestamps is not None:
            valid &= np.isfinite(timestamps)
        samples = samples[valid]
        timestamps = timestamps[valid] if timestamps is not None else None
        cleaned = asset_dir / "trajectory.json"
        _write_json(
            cleaned,
            {
                "samples": samples.tolist(),
                "timestamps": timestamps.tolist() if timestamps is not None else None,
                "units": {"position": "m", "time": "s"},
            },
        )
        metadata = {
            "point_count": int(samples.shape[0]),
            "dimensions": int(samples.shape[1]),
            "timestamp_start_ns": int(round(float(timestamps[0]) * 1e9)) if timestamps is not None and len(timestamps) else None,
            "timestamp_end_ns": int(round(float(timestamps[-1]) * 1e9)) if timestamps is not None and len(timestamps) else None,
        }
    elif operator == "sensor_array_v1":
        timestamps_ns, values, fields, units = load_sensor(source)
        cleaned = asset_dir / "sensor.npz"
        np.savez_compressed(
            cleaned,
            timestamps_ns=timestamps_ns.astype(np.int64),
            values=values.astype(np.float32),
            fields=np.asarray(fields),
            units=np.asarray(units),
        )
        metadata = {
            "sample_count": int(len(values)),
            "dimensions": int(values.shape[1]),
            "fields": fields,
            "units": units,
            "timestamp_start_ns": int(timestamps_ns[0]) if len(timestamps_ns) else None,
            "timestamp_end_ns": int(timestamps_ns[-1]) if len(timestamps_ns) else None,
        }
    else:
        raise OperatorMissing(f"未知清洗算子: {operator}")

    result = dict(asset)
    result.update(
        {
            "clean_path": str(cleaned),
            "status": "cleaned",
            "metadata": metadata,
            "lineage": {
                "source_uri": str(source),
                "source_sha256": sha256_file(source),
                "operator": operator,
                "parameters": config["parameters"].get(asset["modality"], {}),
                "derived_sha256": sha256_file(cleaned),
            },
        }
    )
    return result


def ffprobe(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate:format=duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=30, check=True)
    except FileNotFoundError as exc:
        raise OperatorMissing("视频质检需要本机 ffprobe") from exc
    payload = json.loads(proc.stdout)
    streams = payload.get("streams", [])
    if not streams:
        raise ValueError("视频中没有可解码的视频流")
    stream = streams[0]
    numerator, denominator = (stream.get("avg_frame_rate", "0/1").split("/") + ["1"])[:2]
    fps = float(numerator) / float(denominator or 1)
    return {
        "width": int(stream.get("width", 0)),
        "height": int(stream.get("height", 0)),
        "fps": round(fps, 6),
        "duration_sec": float(payload.get("format", {}).get("duration", 0)),
    }


def probe_audio(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=sample_rate,channels,sample_fmt:format=duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=30, check=True)
    except FileNotFoundError as exc:
        raise OperatorMissing("音频处理需要本机 ffprobe") from exc
    payload = json.loads(proc.stdout)
    streams = payload.get("streams", [])
    if not streams:
        raise ValueError("音频文件中没有可解码的音频流")
    stream = streams[0]
    return {
        "sample_rate": int(stream.get("sample_rate", 0)),
        "channels": int(stream.get("channels", 0)),
        "sample_format": stream.get("sample_fmt"),
        "duration_sec": float(payload.get("format", {}).get("duration", 0)),
    }


def load_pointcloud(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        array = np.asarray(np.load(path), dtype=float)
    elif suffix == ".xyz":
        rows = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                rows.append([float(value) for value in line.split()[:3]])
        array = np.asarray(rows, dtype=float)
    elif suffix == ".pcd":
        array = _load_ascii_pcd(path)
    elif suffix == ".ply":
        array = _load_ascii_ply(path)
    else:
        raise ValueError(f"不支持的点云格式: {suffix}")
    if array.ndim != 2 or array.shape[1] < 3:
        raise ValueError("点云必须是 N×D 数组，且 D>=3")
    return array


def _load_ascii_pcd(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    data_index = next((i for i, line in enumerate(lines) if line.strip().upper().startswith("DATA ")), None)
    if data_index is None or lines[data_index].split()[1].lower() != "ascii":
        raise ValueError("仅支持 ASCII PCD；请先转换为 ASCII PCD/XYZ")
    rows = []
    for line in lines[data_index + 1 :]:
        values = line.split()
        if len(values) >= 3:
            rows.append([float(value) for value in values[:3]])
    return np.asarray(rows, dtype=float)


def _load_ascii_ply(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if "ascii" not in [line.strip().lower() for line in lines[:30]]:
        raise ValueError("仅支持 ASCII PLY；请先转换为 ASCII PLY/XYZ")
    try:
        data_index = next(i for i, line in enumerate(lines) if line.strip().lower() == "end_header")
    except StopIteration as exc:
        raise ValueError("PLY 缺少 end_header") from exc
    rows = []
    for line in lines[data_index + 1 :]:
        values = line.split()
        if len(values) >= 3:
            rows.append([float(value) for value in values[:3]])
    return np.asarray(rows, dtype=float)


def load_trajectory(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        array = np.asarray(np.load(path), dtype=float)
        return _arrays_from_trajectory(array), None
    if suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError("轨迹 CSV 为空")
        keys = list(rows[0])
        stamp_key = next((key for key in keys if key.lower() in {"timestamp", "time", "t", "stamp", "时间"}), None)
        position_keys = [key for key in keys if key != stamp_key and _is_number(rows[0][key])]
        if len(position_keys) < 2:
            raise ValueError("轨迹 CSV 至少需要两个数值位置列")
        samples = np.asarray([[float(row[key]) for key in position_keys] for row in rows], dtype=float)
        timestamps = np.asarray([float(row[stamp_key]) for row in rows], dtype=float) if stamp_key else None
        return samples, timestamps
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return _arrays_from_trajectory(np.asarray(payload, dtype=float)), None
        if not isinstance(payload, dict):
            raise ValueError("轨迹 JSON 必须是数组或对象")
        samples = next((payload[key] for key in ("samples", "trajectory", "points", "states") if key in payload), None)
        if samples is None:
            raise ValueError("轨迹 JSON 缺少 samples/trajectory/points/states")
        timestamps = payload.get("timestamps") or payload.get("time")
        return np.asarray(samples, dtype=float), np.asarray(timestamps, dtype=float) if timestamps is not None else None
    raise ValueError(f"不支持的轨迹格式: {suffix}")


def load_sensor(path: Path) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    lower_name = path.name.lower()
    fields: list[str] = []
    units: list[str] = []
    if lower_name.endswith(".sensor.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("传感器 JSON 必须是对象")
        values = payload.get("values", payload.get("samples"))
        timestamps = payload.get("timestamps_ns", payload.get("timestamps"))
        if values is None or timestamps is None:
            raise ValueError("传感器 JSON 必须包含 values/samples 和 timestamps_ns/timestamps")
        timestamps_ns = _timestamps_to_ns(timestamps, "ns" if "timestamps_ns" in payload else payload.get("time_unit", "s"))
        values_array = np.asarray(values, dtype=float)
        fields = [str(value) for value in payload.get("fields", [])]
        raw_units = payload.get("units", [])
        if isinstance(raw_units, dict):
            units = [str(raw_units.get(field, "")) for field in fields]
        else:
            units = [str(value) for value in raw_units]
    elif lower_name.endswith(".sensor.csv"):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError("传感器 CSV 为空")
        keys = list(rows[0])
        stamp_key = next((key for key in keys if key.lower() in {"timestamp_ns", "timestamp", "time", "t", "stamp", "时间"}), None)
        if stamp_key is None:
            raise ValueError("传感器 CSV 缺少 timestamp_ns/timestamp/time 列")
        fields = [key for key in keys if key != stamp_key and _is_number(rows[0][key])]
        if not fields:
            raise ValueError("传感器 CSV 至少需要一个数值数据列")
        values_array = np.asarray([[float(row[key]) for key in fields] for row in rows], dtype=float)
        timestamps_ns = _timestamps_to_ns(
            [float(row[stamp_key]) for row in rows],
            "ns" if stamp_key.lower() == "timestamp_ns" else "s",
        )
    elif lower_name.endswith(".sensor.npy"):
        array = np.asarray(np.load(path), dtype=float)
        if array.ndim != 2 or array.shape[1] < 2:
            raise ValueError("传感器 NPY 必须为 N×D，首列为秒级时间戳")
        timestamps_ns = _timestamps_to_ns(array[:, 0], "s")
        values_array = array[:, 1:]
    elif lower_name.endswith(".sensor.npz"):
        payload = np.load(path)
        values_array = np.asarray(payload["values"] if "values" in payload else payload["samples"], dtype=float)
        if "timestamps_ns" in payload:
            timestamps_ns = _timestamps_to_ns(payload["timestamps_ns"], "ns")
        elif "timestamps" in payload:
            timestamps_ns = _timestamps_to_ns(payload["timestamps"], "s")
        else:
            raise ValueError("传感器 NPZ 缺少 timestamps_ns/timestamps")
        fields = [str(value) for value in payload["fields"].tolist()] if "fields" in payload else []
        units = [str(value) for value in payload["units"].tolist()] if "units" in payload else []
    else:
        raise ValueError(f"不支持的传感器格式: {path.suffix.lower()}")

    if values_array.ndim != 2 or len(values_array) != len(timestamps_ns):
        raise ValueError("传感器 values 必须为 N×D，且与时间戳等长")
    if not fields:
        fields = [f"value_{index}" for index in range(values_array.shape[1])]
    if len(fields) != values_array.shape[1]:
        raise ValueError("传感器 fields 数量必须与 values 维度一致")
    if not units:
        units = [""] * values_array.shape[1]
    if len(units) != values_array.shape[1]:
        raise ValueError("传感器 units 数量必须与 values 维度一致")
    return timestamps_ns, values_array, fields, units


def _timestamps_to_ns(values: Any, unit: str) -> np.ndarray:
    timestamps = np.asarray(values, dtype=float)
    if timestamps.ndim != 1 or not np.all(np.isfinite(timestamps)):
        raise ValueError("时间戳必须是一维有限数值数组")
    factors = {"ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9}
    if unit not in factors:
        raise ValueError(f"不支持的时间单位: {unit}")
    return np.rint(timestamps * factors[unit]).astype(np.int64)


def load_pcm16(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        if handle.getsampwidth() != 2 or handle.getnchannels() != 1:
            raise ValueError("标准音频必须是单声道 16-bit PCM WAV")
        sample_rate = handle.getframerate()
        samples = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    return samples, sample_rate


def _arrays_from_trajectory(array: np.ndarray) -> np.ndarray:
    if array.ndim != 2 or array.shape[1] < 2:
        raise ValueError("轨迹必须是 N×D 数组，且 D>=2")
    return array


def _is_number(value: Any) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def quality_asset(asset: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    operator = config["operators"]["quality"][asset["modality"]]
    path = Path(asset["clean_path"])
    params = config["parameters"][asset["modality"]]
    failures = []

    if operator == "image_quality_v1":
        with Image.open(path) as image:
            image_report = analyze_image_usability(
                np.asarray(image),
                min_width=int(params["min_width"]),
                min_height=int(params["min_height"]),
                max_dark_ratio=float(params["max_dark_ratio"]),
                min_contrast_std=float(params["min_contrast"]),
                min_gradient_sharpness=float(params["min_sharpness"]),
            )
        metrics = {
            **asset["metadata"],
            **image_report["metrics"],
            "sharpness": image_report["metrics"].get("gradient_sharpness", 0.0),
            "contrast": image_report["metrics"].get("contrast_std", 0.0),
        }
        checks = {
            **image_report["checks"],
            "max_width": metrics["width"] <= params["max_width"],
            "max_height": metrics["height"] <= params["max_height"],
        }
    elif operator == "video_quality_v1":
        metrics = {**asset["metadata"], **ffprobe(path)}
        checks = {
            "min_duration_sec": metrics["duration_sec"] >= params["min_duration_sec"],
            "min_width": metrics["width"] >= params["min_width"],
            "min_height": metrics["height"] >= params["min_height"],
        }
    elif operator == "audio_quality_v1":
        samples, sample_rate = load_pcm16(path)
        clipping_ratio = float(np.mean(np.abs(samples) >= 0.999)) if len(samples) else 1.0
        silence_ratio = float(np.mean(np.abs(samples) < params["silence_threshold"])) if len(samples) else 1.0
        metrics = {
            "sample_rate": sample_rate,
            "channels": 1,
            "duration_sec": round(len(samples) / sample_rate if sample_rate else 0.0, 6),
            "clipping_ratio": round(clipping_ratio, 6),
            "silence_ratio": round(silence_ratio, 6),
        }
        checks = {
            "target_sample_rate": sample_rate == params["target_sample_rate"],
            "min_duration_sec": metrics["duration_sec"] >= params["min_duration_sec"],
            "max_clipping_ratio": clipping_ratio <= params["max_clipping_ratio"],
            "max_silence_ratio": silence_ratio <= params["max_silence_ratio"],
        }
    elif operator == "pointcloud_quality_v1":
        points = np.load(path)["points"]
        finite_ratio = float(np.mean(np.all(np.isfinite(points), axis=1))) if len(points) else 0.0
        extent = np.ptp(points, axis=0) if len(points) else np.zeros(3)
        metrics = {
            "point_count": int(len(points)),
            "finite_ratio": round(finite_ratio, 6),
            "max_extent_m": round(float(np.max(extent)), 6),
        }
        checks = {
            "min_points": metrics["point_count"] >= params["min_points"],
            "min_finite_ratio": metrics["finite_ratio"] >= params["min_finite_ratio"],
            "min_extent_m": metrics["max_extent_m"] >= params["min_extent_m"],
            "max_extent_m": metrics["max_extent_m"] <= params["max_extent_m"],
        }
    elif operator == "text_quality_v1":
        text = path.read_text(encoding="utf-8").strip()
        tokens = re.findall(r"[\w\u3400-\u9fff]+", text.lower())
        unique_ratio = len(set(tokens)) / max(len(tokens), 1)
        replacement_ratio = text.count("\ufffd") / max(len(text), 1)
        metrics = {
            "characters": len(text),
            "token_count": len(tokens),
            "unique_token_ratio": round(unique_ratio, 6),
            "replacement_char_ratio": round(replacement_ratio, 6),
        }
        checks = {
            "min_chars": metrics["characters"] >= params["min_chars"],
            "max_chars": metrics["characters"] <= params["max_chars"],
            "min_unique_token_ratio": metrics["unique_token_ratio"] >= params["min_unique_token_ratio"],
            "max_replacement_char_ratio": metrics["replacement_char_ratio"] <= params["max_replacement_char_ratio"],
        }
    elif operator == "sensor_quality_v1":
        payload = np.load(path)
        timestamps_ns = np.asarray(payload["timestamps_ns"], dtype=np.int64)
        values = np.asarray(payload["values"], dtype=float)
        deltas_ns = np.diff(timestamps_ns)
        finite_ratio = float(np.mean(np.isfinite(values))) if values.size else 0.0
        duplicate_ratio = float(np.mean(deltas_ns == 0)) if len(deltas_ns) else 0.0
        jitter_ms = float(np.std(deltas_ns) / 1e6) if len(deltas_ns) else 0.0
        metrics = {
            "sample_count": int(len(values)),
            "dimensions": int(values.shape[1]) if values.ndim == 2 else 0,
            "finite_ratio": round(finite_ratio, 6),
            "duplicate_timestamp_ratio": round(duplicate_ratio, 6),
            "timestamps_monotonic": bool(len(timestamps_ns) < 2 or np.all(deltas_ns > 0)),
            "interval_jitter_ms": round(jitter_ms, 6),
            "duration_sec": round(float(timestamps_ns[-1] - timestamps_ns[0]) / 1e9, 6) if len(timestamps_ns) > 1 else 0.0,
        }
        checks = {
            "min_samples": metrics["sample_count"] >= params["min_samples"],
            "max_nonfinite_ratio": 1.0 - finite_ratio <= params["max_nonfinite_ratio"],
            "timestamps_monotonic": metrics["timestamps_monotonic"],
            "max_duplicate_timestamp_ratio": duplicate_ratio <= params["max_duplicate_timestamp_ratio"],
            "max_interval_jitter_ms": jitter_ms <= params["max_interval_jitter_ms"],
        }
    elif operator == "trajectory_quality_v1":
        payload = json.loads(path.read_text(encoding="utf-8"))
        samples = np.asarray(payload["samples"], dtype=float)
        timestamps = np.asarray(payload["timestamps"], dtype=float) if payload.get("timestamps") is not None else None
        if timestamps is not None and len(timestamps) == len(samples) and len(timestamps) > 1:
            deltas = np.diff(timestamps)
            duration = float(timestamps[-1] - timestamps[0])
            monotonic = bool(np.all(deltas > 0))
            speeds = np.linalg.norm(np.diff(samples[:, :3], axis=0), axis=1) / np.maximum(deltas, 1e-12)
            max_speed = float(np.max(speeds))
        else:
            duration, monotonic, max_speed = 0.0, False, float("inf")
        step_lengths = np.linalg.norm(np.diff(samples[:, :3], axis=0), axis=1) if len(samples) > 1 else np.array([])
        metrics = {
            "point_count": int(len(samples)),
            "duration_sec": round(duration, 6),
            "timestamps_monotonic": monotonic,
            "max_step_m": round(float(np.max(step_lengths)) if len(step_lengths) else 0.0, 6),
            "max_speed_mps": round(max_speed, 6),
        }
        checks = {
            "min_points": metrics["point_count"] >= params["min_points"],
            "timestamps_monotonic": monotonic,
            "min_duration_sec": duration >= params["min_duration_sec"],
            "max_step_m": metrics["max_step_m"] <= params["max_step_m"],
        }
    else:
        raise OperatorMissing(f"未知质检算子: {operator}")

    if asset["metadata"].get("duplicate_of"):
        checks["duplicate"] = False
    failures = [name for name, passed in checks.items() if not passed]
    return {"passed": not failures, "checks": checks, "metrics": metrics, "failures": failures}


def detect_duplicates(assets: list[dict[str, Any]], config: dict[str, Any]) -> None:
    seen: dict[str, list[dict[str, Any]]] = {"image": [], "text": []}
    for asset in assets:
        if asset.get("status") != "cleaned":
            continue
        modality = asset["modality"]
        if modality == "image":
            current = asset["metadata"]["dhash"]
            limit = config["parameters"]["image"]["duplicate_hamming_distance"]
            duplicate = next((item for item in seen["image"] if _hamming_distance(current, item["metadata"]["dhash"]) <= limit), None)
        elif modality == "text":
            current = asset["metadata"]["sha256"]
            duplicate = next((item for item in seen["text"] if item["metadata"]["sha256"] == current), None)
        else:
            continue
        if duplicate:
            asset["metadata"]["duplicate_of"] = duplicate["asset_id"]
        else:
            seen[modality].append(asset)


def annotate_asset(asset: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    model = config["operators"]["annotate"][asset["modality"]]
    if model == "command_v1":
        command = config["annotation"]["commands"][asset["modality"]]
        if not command:
            raise OperatorMissing(f"{asset['modality']} 标注模型命令未配置")
        context = {
            "asset_id": asset["asset_id"],
            "modality": asset["modality"],
            "input_path": asset["clean_path"],
            "metadata": asset.get("metadata", {}),
            "output_schema": {"labels": ["string"], "summary": "string", "attributes": {}},
        }
        proc = subprocess.run(
            command,
            input=json.dumps(context, ensure_ascii=False),
            capture_output=True,
            text=True,
            timeout=config["annotation"]["command_timeout_sec"],
            check=True,
        )
        result = json.loads(proc.stdout)
        if not isinstance(result, dict):
            raise ValueError("自定义标注模型必须输出 JSON 对象")
        return {"model": "command_v1", **result}
    if model != "rule_v1":
        raise OperatorMissing(f"未知标注模型: {model}")

    modality = asset["modality"]
    metrics = asset.get("metadata", {})
    if modality == "image":
        return _rule_image(asset)
    if modality == "video":
        duration = metrics.get("duration_sec", 0)
        return {
            "model": "rule_v1",
            "labels": ["video", "short" if duration < 10 else "long"],
            "summary": f"视频时长 {duration:.3f}s，{metrics.get('width', 0)}×{metrics.get('height', 0)}",
            "attributes": {key: metrics.get(key) for key in ("duration_sec", "fps", "width", "height")},
        }
    if modality == "audio":
        qc_metrics = asset.get("qc", {}).get("metrics", {})
        duration = metrics.get("duration_sec", 0)
        return {
            "model": "rule_v1",
            "labels": ["audio", "mostly_silent" if qc_metrics.get("silence_ratio", 0) > 0.8 else "active"],
            "summary": f"音频时长 {duration:.3f}s，采样率 {metrics.get('sample_rate', 0)}Hz",
            "attributes": {
                "duration_sec": duration,
                "sample_rate": metrics.get("sample_rate"),
                "silence_ratio": qc_metrics.get("silence_ratio"),
            },
        }
    if modality == "pointcloud":
        points = np.load(asset["clean_path"])["points"]
        extent = np.ptp(points, axis=0) if len(points) else np.zeros(3)
        return {
            "model": "rule_v1",
            "labels": ["pointcloud", "dense" if len(points) >= 1000 else "sparse"],
            "summary": f"点云含 {len(points)} 个点",
            "attributes": {"point_count": int(len(points)), "extent_xyz": extent.round(6).tolist()},
        }
    if modality == "text":
        text = Path(asset["clean_path"]).read_text(encoding="utf-8")
        words = re.findall(r"[A-Za-z0-9_]+|[\u3400-\u9fff]{2,}", text.lower())
        keywords = [word for word, _ in Counter(words).most_common(5)]
        return {
            "model": "rule_v1",
            "labels": ["text", "instruction" if any(word in text.lower() for word in ("抓", "移动", "导航", "pick", "move", "navigate")) else "description"],
            "summary": text[:160].replace("\n", " "),
            "attributes": {"keywords": keywords, "token_count": len(words)},
        }
    if modality == "sensor":
        payload = np.load(asset["clean_path"])
        timestamps_ns = np.asarray(payload["timestamps_ns"], dtype=np.int64)
        values = np.asarray(payload["values"], dtype=float)
        fields = [str(value) for value in payload["fields"].tolist()]
        duration = float(timestamps_ns[-1] - timestamps_ns[0]) / 1e9 if len(timestamps_ns) > 1 else 0.0
        return {
            "model": "rule_v1",
            "labels": ["sensor", "multichannel" if values.shape[1] > 1 else "single_channel"],
            "summary": f"传感器时序 {len(values)} 点，{values.shape[1]} 通道，时长 {duration:.6f}s",
            "attributes": {
                "sample_count": int(len(values)),
                "dimensions": int(values.shape[1]),
                "fields": fields,
                "duration_sec": round(duration, 6),
            },
        }
    payload = json.loads(Path(asset["clean_path"]).read_text(encoding="utf-8"))
    samples = np.asarray(payload["samples"], dtype=float)
    path_length = float(np.sum(np.linalg.norm(np.diff(samples[:, :3], axis=0), axis=1))) if len(samples) > 1 else 0.0
    return {
        "model": "rule_v1",
        "labels": ["trajectory", "long" if path_length >= 1.0 else "short"],
        "summary": f"轨迹 {len(samples)} 点，路径长度 {path_length:.6f}m",
        "attributes": {"point_count": int(len(samples)), "path_length_m": round(path_length, 6)},
    }


def _rule_image(asset: dict[str, Any]) -> dict[str, Any]:
    with Image.open(asset["clean_path"]) as image:
        gray = np.asarray(image.convert("L"), dtype=np.float32)
    mean = float(gray.mean())
    light = "dark" if mean < 60 else "bright" if mean > 195 else "normal"
    return {
        "model": "rule_v1",
        "labels": ["image", light, "landscape" if gray.shape[1] > gray.shape[0] else "portrait"],
        "summary": f"{gray.shape[1]}×{gray.shape[0]} 图像，平均亮度 {mean:.2f}",
        "attributes": {"mean_luminance": round(mean, 6), "width": int(gray.shape[1]), "height": int(gray.shape[0])},
    }


def retry_call(function: Callable[[], Any], retries: int) -> tuple[Any, int]:
    attempts = 0
    while True:
        attempts += 1
        try:
            return function(), attempts
        except Exception:
            if attempts > retries:
                raise
