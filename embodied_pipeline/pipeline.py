from __future__ import annotations

import json
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import validate_config
from .intent import parse_intent
from .operators import (
    annotate_asset,
    clean_asset,
    detect_duplicates,
    discover_records,
    quality_asset,
    retry_call,
    sha256_file,
    validate_operators,
)
from .postprocessing import postprocess_trajectory_asset


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class Pipeline:
    def __init__(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        config: dict[str, Any],
        prompt: str = "执行完整流程",
        approve_critical: bool = False,
    ) -> None:
        validate_config(config)
        self.input_dir = Path(input_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.config = config
        self.prompt = prompt
        self.approve_critical = approve_critical
        self.intent = parse_intent(prompt, config)
        self.records: list[dict[str, Any]] = []
        self.stages: list[dict[str, Any]] = []
        self.anomalies: list[dict[str, Any]] = []
        self.status = "running"
        self.confirmation: dict[str, Any] | None = None
        self.quality_metrics: dict[str, Any] | None = None
        self.started_at = utc_now()
        self.start_time = time.monotonic()
        self.run_id = f"{datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"

    def plan(self) -> dict[str, Any]:
        return {
            "input_dir": str(self.input_dir),
            "output_dir": str(self.output_dir),
            "prompt": self.prompt,
            "intent": self.intent,
            "operators": {
                stage: {modality: value for modality, value in self.config["operators"][stage].items() if modality in self.intent["modalities"]}
                for stage in self.intent["effective_stages"]
                if stage in self.config["operators"]
            },
            "max_quality_failure_rate": self.config["pipeline"]["max_quality_failure_rate"],
            "pause_above_failure_rate": not self.approve_critical,
        }

    def run(self) -> dict[str, Any]:
        if not self.input_dir.is_dir():
            raise FileNotFoundError(f"输入目录不存在: {self.input_dir}")
        if self.output_dir.exists() and any(self.output_dir.iterdir()):
            raise FileExistsError(f"输出目录非空，拒绝覆盖已有数据: {self.output_dir}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "logs").mkdir(exist_ok=True)
        (self.output_dir / "reports").mkdir(exist_ok=True)
        (self.output_dir / "work").mkdir(exist_ok=True)
        self._event("pipeline", "info", "pipeline_started", {"run_id": self.run_id, "plan": self.plan()})

        if not self._run_stage("ingest", self._discover):
            self.status = "failed"
            return self._finish()

        discovered_modalities = sorted({asset["modality"] for record in self.records for asset in record["assets"]})
        missing = validate_operators(self.config, self.intent["effective_stages"], discovered_modalities)
        if missing and not self.approve_critical:
            self.confirmation = {
                "code": "MISSING_OPERATOR",
                "message": "检测到缺失或未配置的算子，需要人工确认后才能继续。",
                "details": missing,
                "override": "使用 --approve-critical 继续；缺失算子影响的数据将进入 quarantine。",
            }
            self.status = "needs_confirmation"
            self._event("preflight", "warning", "needs_confirmation", self.confirmation)
            return self._finish()

        actions = {
            "clean": self._clean,
            "quality": self._quality,
            "postprocess": self._postprocess,
            "annotate": self._annotate,
            "align": self._align,
            "export": self._export,
        }
        for stage in self.intent["effective_stages"]:
            if not self._run_stage(stage, actions[stage]):
                self.status = "failed"
                return self._finish()
            if self.status == "needs_confirmation":
                return self._finish()

        self.status = "success"
        return self._finish()

    def _run_stage(self, name: str, action: Any) -> bool:
        started = time.monotonic()
        input_assets = self._asset_count()
        self._event(name, "info", "stage_started", {"input_assets": input_assets})
        try:
            metrics = action() or {}
            elapsed = time.monotonic() - started
            stage = {
                "name": name,
                "status": "needs_confirmation" if self.status == "needs_confirmation" else "completed",
                "input_assets": metrics.get("input_assets", input_assets),
                "output_assets": self._asset_count(),
                "elapsed_sec": round(elapsed, 6),
                "metrics": metrics,
                "anomalies": [item for item in self.anomalies if item.get("stage") == name],
            }
            self.stages.append(stage)
            self._event(name, "info", "stage_completed", {key: stage[key] for key in ("elapsed_sec", "input_assets", "output_assets")})
            self._write_report()
        except Exception as exc:
            elapsed = time.monotonic() - started
            anomaly = {"stage": name, "asset_id": None, "error": f"{type(exc).__name__}: {exc}"}
            self.anomalies.append(anomaly)
            self.stages.append(
                {
                    "name": name,
                    "status": "failed",
                    "input_assets": input_assets,
                    "output_assets": self._asset_count(),
                    "elapsed_sec": round(elapsed, 6),
                    "metrics": {},
                    "anomalies": [anomaly],
                }
            )
            self._event(name, "error", "stage_failed", anomaly)
            self._write_report()
            return False
        return True

    def _discover(self) -> dict[str, Any]:
        records = discover_records(self.input_dir, self.config)
        allowed = set(self.intent["modalities"])
        for record in records:
            record["assets"] = [asset for asset in record["assets"] if asset["modality"] in allowed]
            record["status"] = "pending"
        self.records = [record for record in records if record["assets"]]
        if not self.records:
            raise ValueError("输入目录中没有找到与任务意图匹配的数据")
        self._event(
            "ingest",
            "info",
            "records_discovered",
            {"records": len(self.records), "assets": self._asset_count(), "modalities": sorted({asset["modality"] for record in self.records for asset in record["assets"]})},
        )
        return {"input_assets": self._asset_count(), "records": len(self.records)}

    def _clean(self) -> dict[str, Any]:
        retries = int(self.config["pipeline"]["retry_count"])
        policy = self.config["pipeline"]["on_error"]
        for record in self.records:
            for index, asset in enumerate(record["assets"]):
                try:
                    cleaned, attempts = retry_call(
                        lambda asset=asset: clean_asset(asset, self.output_dir / "work" / "clean", self.config),
                        retries,
                    )
                    cleaned["attempts"] = attempts
                    record["assets"][index] = cleaned
                except Exception as exc:
                    failed = dict(asset)
                    failed["status"] = "dropped" if policy == "drop" else "failed_clean"
                    failed["error"] = f"{type(exc).__name__}: {exc}"
                    record["assets"][index] = failed
                    self._anomaly("clean", asset["asset_id"], failed["error"], {"policy": policy})
        all_assets = [asset for record in self.records for asset in record["assets"]]
        detect_duplicates(all_assets, self.config)
        for record in self.records:
            record["status"] = "cleaned" if all(asset["status"] == "cleaned" for asset in record["assets"]) else "quarantined"
        duplicates = sum(bool(asset.get("metadata", {}).get("duplicate_of")) for asset in all_assets)
        return {
            "cleaned_assets": sum(asset["status"] == "cleaned" for asset in all_assets),
            "failed_assets": sum(asset["status"] == "failed_clean" for asset in all_assets),
            "dropped_assets": sum(asset["status"] == "dropped" for asset in all_assets),
            "duplicates_detected": duplicates,
        }

    def _quality(self) -> dict[str, Any]:
        for record in self.records:
            for asset in record["assets"]:
                if asset["status"] != "cleaned":
                    asset["qc"] = {"passed": False, "failures": [asset["status"]], "metrics": {}}
                    continue
                try:
                    asset["qc"] = quality_asset(asset, self.config)
                    asset["status"] = "accepted" if asset["qc"]["passed"] else "rejected_qc"
                    if not asset["qc"]["passed"]:
                        self._anomaly("quality", asset["asset_id"], "quality check failed", asset["qc"])
                except Exception as exc:
                    asset["status"] = "rejected_qc"
                    asset["qc"] = {"passed": False, "failures": ["quality_error"], "metrics": {}, "error": f"{type(exc).__name__}: {exc}"}
                    self._anomaly("quality", asset["asset_id"], asset["qc"]["error"])
            record["status"] = "accepted" if all(asset["status"] == "accepted" for asset in record["assets"]) else "quarantined"

        total = len(self.records)
        passed = sum(record["status"] == "accepted" for record in self.records)
        rate = passed / total if total else 0.0
        failure_rate = 1.0 - rate
        threshold = float(self.config["pipeline"]["max_quality_failure_rate"])
        metrics = {
            "records_total": total,
            "records_passed": passed,
            "qc_pass_rate": round(rate, 6),
            "qc_failure_rate": round(failure_rate, 6),
            "failure_threshold": threshold,
            "confirmation_triggered": failure_rate > threshold and not self.approve_critical,
        }
        self.quality_metrics = metrics
        if metrics["confirmation_triggered"]:
            self.confirmation = {
                "code": "QC_FAILURE_RATE_EXCEEDED",
                "message": "质检不通过率超过配置阈值，继续标注/导出前需要人工确认。",
                "observed_failure_rate": metrics["qc_failure_rate"],
                "threshold": threshold,
                "override": "检查 quarantine 异常后，使用 --approve-critical 继续。",
            }
            self.status = "needs_confirmation"
            self._event("quality", "warning", "needs_confirmation", self.confirmation)
        return metrics

    def _annotate(self) -> dict[str, Any]:
        failures = 0
        annotated = 0
        for record in self.records:
            if record.get("status") == "quarantined":
                continue
            for asset in record["assets"]:
                if asset["status"] not in {"cleaned", "accepted"}:
                    continue
                try:
                    asset["annotation"] = retry_call(
                        lambda asset=asset: annotate_asset(asset, self.config),
                        int(self.config["pipeline"]["retry_count"]),
                    )[0]
                    annotated += 1
                except Exception as exc:
                    failures += 1
                    asset["annotation_error"] = f"{type(exc).__name__}: {exc}"
                    asset["status"] = "rejected_annotation"
                    self._anomaly("annotate", asset["asset_id"], asset["annotation_error"])
            if any(asset["status"] == "rejected_annotation" for asset in record["assets"]):
                record["status"] = "quarantined"
        return {
            "annotated_assets": annotated,
            "annotation_failures": failures,
            "models": self.config["operators"]["annotate"],
        }

    def _postprocess(self) -> dict[str, Any]:
        processed = 0
        skipped = 0
        failed = 0
        cropped_samples = 0
        for record in self.records:
            if record.get("status") != "accepted":
                continue
            for index, asset in enumerate(record["assets"]):
                if asset.get("status") != "accepted" or asset["modality"] != "trajectory":
                    continue
                try:
                    updated, attempts = retry_call(
                        lambda asset=asset: postprocess_trajectory_asset(
                            asset,
                            self.output_dir / "work" / "postprocess",
                            self.config,
                        ),
                        int(self.config["pipeline"]["retry_count"]),
                    )
                    updated["postprocess_attempts"] = attempts
                    record["assets"][index] = updated
                    report = updated["postprocess"]
                    if report["status"] == "skipped":
                        skipped += 1
                        self._event(
                            "postprocess",
                            "warning",
                            "operator_skipped",
                            {"asset_id": asset["asset_id"], "reason": report["reason"]},
                        )
                    elif updated["status"] == "rejected_postprocess":
                        failed += 1
                        self._anomaly(
                            "postprocess",
                            asset["asset_id"],
                            updated["postprocess_error"],
                            report,
                        )
                    else:
                        processed += 1
                        cropped_samples += int(report["crop"]["cropped_sample_count"])
                except Exception as exc:
                    failed += 1
                    rejected = dict(asset)
                    rejected["status"] = "rejected_postprocess"
                    rejected["postprocess_error"] = f"{type(exc).__name__}: {exc}"
                    record["assets"][index] = rejected
                    self._anomaly("postprocess", asset["asset_id"], rejected["postprocess_error"])
            if any(asset["status"] == "rejected_postprocess" for asset in record["assets"]):
                record["status"] = "quarantined"
        return {
            "processed_trajectories": processed,
            "skipped_trajectories": skipped,
            "failed_trajectories": failed,
            "cropped_samples": cropped_samples,
            "operator": self.config["operators"]["postprocess"].get("trajectory"),
        }

    def _align(self) -> dict[str, Any]:
        params = self.config["alignment"]
        target_hz = float(params["target_hz"])
        step_ns = max(1, int(round(1e9 / target_hz)))
        max_delta_ns = int(round(float(params["max_time_delta_ms"]) * 1e6))
        max_hold_ns = int(round(float(params["max_hold_ms"]) * 1e6))
        required = set(params["required_modalities"])
        total_samples = 0
        dropped_samples = 0
        aligned_records = 0

        for record in self.records:
            record["aligned_samples"] = []
            if record.get("status") != "accepted":
                record["alignment"] = {"status": "skipped_quarantined", "sample_count": 0}
                continue

            base_ns = int(record.get("start_time_ns", 0))
            temporal_streams: list[dict[str, Any]] = []
            discrete_assets: list[dict[str, Any]] = []
            missing_timestamp_assets = []
            available_modalities = {asset["modality"] for asset in record["assets"] if asset.get("status") == "accepted"}

            for asset in record["assets"]:
                if asset.get("status") != "accepted":
                    continue
                if asset["modality"] in {"sensor", "trajectory"}:
                    stream = self._load_temporal_stream(asset, base_ns)
                    if stream is None:
                        missing_timestamp_assets.append(asset["asset_id"])
                    else:
                        temporal_streams.append(stream)
                else:
                    interval = self._asset_interval(asset, base_ns)
                    if interval is None:
                        missing_timestamp_assets.append(asset["asset_id"])
                    else:
                        discrete_assets.append({"asset": asset, "start_ns": interval[0], "end_ns": interval[1]})

            bounds = [(int(stream["timestamps_ns"][0]), int(stream["timestamps_ns"][-1])) for stream in temporal_streams]
            if not bounds:
                bounds = [(item["start_ns"], item["end_ns"] if item["end_ns"] is not None else item["start_ns"]) for item in discrete_assets]
            if not bounds:
                record["alignment"] = {
                    "status": "time_sync_missing",
                    "sample_count": 0,
                    "missing_timestamp_assets": missing_timestamp_assets,
                }
                self._anomaly("align", None, "record has no usable timestamps", {"record_id": record["record_id"]})
                if required:
                    record["status"] = "quarantined"
                continue

            start_ns = min(start for start, _ in bounds)
            end_ns = max(end for _, end in bounds)
            timeline = np.arange(start_ns, end_ns + 1, step_ns, dtype=np.int64)
            if len(timeline) == 0 or int(timeline[-1]) != end_ns:
                timeline = np.append(timeline, np.int64(end_ns))

            expected_modalities = available_modalities | required
            valid_samples = []
            for timestamp_ns in timeline.tolist():
                modalities: dict[str, list[dict[str, Any]]] = {}
                interpolated_modalities = set()
                observed_deltas_ms = []

                for stream in temporal_streams:
                    observation = self._interpolate_stream(stream, timestamp_ns, max_delta_ns)
                    if observation is None:
                        continue
                    modality = stream["modality"]
                    modalities.setdefault(modality, []).append(observation)
                    observed_deltas_ms.append(observation["source_delta_ms"])
                    if observation["interpolated"]:
                        interpolated_modalities.add(modality)

                for item in discrete_assets:
                    delta_ns = self._discrete_delta_ns(item, timestamp_ns, max_delta_ns, max_hold_ns)
                    if delta_ns is None:
                        continue
                    modality = item["asset"]["modality"]
                    modalities.setdefault(modality, []).append(
                        {"asset_id": item["asset"]["asset_id"], "source_delta_ms": round(delta_ns / 1e6, 6)}
                    )
                    observed_deltas_ms.append(delta_ns / 1e6)

                matched = set(modalities)
                if not modalities or not required.issubset(matched):
                    dropped_samples += 1
                    continue
                missing = sorted(expected_modalities - matched)
                valid_samples.append(
                    {
                        "sample_id": f"{record['record_id']}:{timestamp_ns}",
                        "episode_id": record["record_id"],
                        "timestamp_ns": timestamp_ns,
                        "modalities": modalities,
                        "alignment_quality": {
                            "score": round(len(matched) / max(len(expected_modalities), 1), 6),
                            "max_source_delta_ms": round(max(observed_deltas_ms, default=0.0), 6),
                            "matched_modalities": sorted(matched),
                            "missing_modalities": missing,
                            "interpolated_modalities": sorted(interpolated_modalities),
                        },
                    }
                )

            record["aligned_samples"] = valid_samples
            total_samples += len(valid_samples)
            if valid_samples:
                aligned_records += 1
                record["alignment"] = {
                    "status": "partial" if missing_timestamp_assets else "aligned",
                    "timebase": record.get("timebase", "episode_relative_ns"),
                    "target_hz": target_hz,
                    "timeline_start_ns": start_ns,
                    "timeline_end_ns": end_ns,
                    "sample_count": len(valid_samples),
                    "missing_timestamp_assets": missing_timestamp_assets,
                }
            else:
                record["status"] = "quarantined"
                record["alignment"] = {
                    "status": "alignment_quality_failed",
                    "sample_count": 0,
                    "required_modalities": sorted(required),
                    "missing_timestamp_assets": missing_timestamp_assets,
                }
                self._anomaly(
                    "align",
                    None,
                    "no aligned sample satisfies required modalities",
                    {"record_id": record["record_id"], "required_modalities": sorted(required)},
                )

        return {
            "target_hz": target_hz,
            "aligned_records": aligned_records,
            "aligned_samples": total_samples,
            "dropped_samples": dropped_samples,
            "required_modalities": sorted(required),
        }

    @staticmethod
    def _load_temporal_stream(asset: dict[str, Any], base_ns: int) -> dict[str, Any] | None:
        if asset["modality"] == "sensor":
            with np.load(asset["clean_path"]) as payload:
                timestamps_ns = np.asarray(payload["timestamps_ns"], dtype=np.int64) + base_ns
                values = np.asarray(payload["values"], dtype=float)
        else:
            payload = json.loads(Path(asset["clean_path"]).read_text(encoding="utf-8"))
            if payload.get("timestamps") is None:
                return None
            timestamps_ns = np.rint(np.asarray(payload["timestamps"], dtype=float) * 1e9).astype(np.int64) + base_ns
            values = np.asarray(payload["samples"], dtype=float)
        valid = np.isfinite(timestamps_ns) & np.all(np.isfinite(values), axis=1)
        timestamps_ns = timestamps_ns[valid]
        values = values[valid]
        if not len(timestamps_ns) or len(timestamps_ns) != len(values):
            return None
        return {
            "asset_id": asset["asset_id"],
            "modality": asset["modality"],
            "timestamps_ns": timestamps_ns,
            "values": values,
        }

    @staticmethod
    def _asset_interval(asset: dict[str, Any], base_ns: int) -> tuple[int, int | None] | None:
        if asset.get("timestamp_start_ns") is None:
            return None
        start_ns = base_ns + int(asset["timestamp_start_ns"])
        end_ns = asset.get("timestamp_end_ns")
        if end_ns is not None:
            return start_ns, base_ns + int(end_ns)
        duration_sec = asset.get("metadata", {}).get("duration_sec")
        if duration_sec is not None and asset["modality"] in {"audio", "video"}:
            return start_ns, start_ns + int(round(float(duration_sec) * 1e9))
        return start_ns, None

    @staticmethod
    def _interpolate_stream(stream: dict[str, Any], timestamp_ns: int, max_delta_ns: int) -> dict[str, Any] | None:
        timestamps = stream["timestamps_ns"]
        values = stream["values"]
        if timestamp_ns < int(timestamps[0]) or timestamp_ns > int(timestamps[-1]):
            return None
        right = int(np.searchsorted(timestamps, timestamp_ns, side="left"))
        if right < len(timestamps) and int(timestamps[right]) == timestamp_ns:
            value = values[right]
            delta_ns = 0
            interpolated = False
        else:
            left = right - 1
            if left < 0 or right >= len(timestamps):
                return None
            left_delta = timestamp_ns - int(timestamps[left])
            right_delta = int(timestamps[right]) - timestamp_ns
            delta_ns = min(left_delta, right_delta)
            if delta_ns > max_delta_ns:
                return None
            fraction = left_delta / (left_delta + right_delta)
            value = values[left] + (values[right] - values[left]) * fraction
            interpolated = True
        return {
            "asset_id": stream["asset_id"],
            "values": np.asarray(value, dtype=float).tolist(),
            "interpolated": interpolated,
            "source_delta_ms": round(delta_ns / 1e6, 6),
        }

    @staticmethod
    def _discrete_delta_ns(item: dict[str, Any], timestamp_ns: int, max_delta_ns: int, max_hold_ns: int) -> int | None:
        start_ns = item["start_ns"]
        end_ns = item["end_ns"]
        if end_ns is None:
            delta_ns = abs(timestamp_ns - start_ns)
            if timestamp_ns > start_ns and timestamp_ns - start_ns > max_hold_ns:
                return None
        elif start_ns <= timestamp_ns <= end_ns:
            return 0
        else:
            delta_ns = min(abs(timestamp_ns - start_ns), abs(timestamp_ns - end_ns))
        return delta_ns if delta_ns <= max_delta_ns else None

    def _export(self) -> dict[str, Any]:
        export_format = self.config["export"]["format"]
        if export_format != "jsonl":
            raise ValueError(f"当前支持 export.format=jsonl，收到: {export_format}")
        export_dir = self.output_dir / "export"
        if export_dir.exists():
            shutil.rmtree(export_dir)
        export_dir.mkdir(parents=True)
        accepted_path = export_dir / "accepted"
        quarantine_path = export_dir / "quarantine"
        accepted_path.mkdir()
        quarantine_path.mkdir()
        all_entries = []
        aligned_samples = []
        accepted_count = 0
        quarantined_count = 0

        for record in self.records:
            entry = {
                "schema_version": self.config["export"]["schema_version"],
                "dataset": self.config["dataset"],
                "record_id": record["record_id"],
                "episode_id": record["record_id"],
                "source": record["source"],
                "status": record.get("status", "pending"),
                "modalities": [],
            }
            entry.update(
                {
                    key: record[key]
                    for key in ("robot_id", "embodiment_type", "task_instruction", "start_time_ns", "timebase")
                    if key in record
                }
            )
            if "alignment" in record:
                entry["alignment"] = record["alignment"]
            is_accepted = record.get("status") == "accepted"
            target_root = accepted_path if is_accepted else quarantine_path
            if is_accepted:
                accepted_count += 1
            else:
                quarantined_count += 1
            for asset in record["assets"]:
                modality_entry = {
                    "asset_id": asset["asset_id"],
                    "modality": asset["modality"],
                    "status": asset["status"],
                    "metadata": asset.get("metadata", {}),
                    "lineage": asset.get("lineage", {}),
                    "qc": asset.get("qc"),
                    "annotation": asset.get("annotation"),
                    "postprocess": asset.get("postprocess"),
                    "error": asset.get("error") or asset.get("postprocess_error") or asset.get("annotation_error"),
                }
                if asset.get("clean_path"):
                    source = Path(asset["clean_path"])
                    destination = target_root / "assets" / record["record_id"] / f"{asset['asset_id']}{source.suffix}"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if self.config["export"]["copy_assets"]:
                        shutil.copy2(source, destination)
                        modality_entry["path"] = destination.relative_to(target_root).as_posix()
                        modality_entry["sha256"] = sha256_file(destination)
                    else:
                        modality_entry["path"] = str(source)
                        modality_entry["sha256"] = sha256_file(source)
                entry["modalities"].append(modality_entry)
            all_entries.append(entry)
            aligned_samples.extend(
                {**sample, "record_status": entry["status"]}
                for sample in record.get("aligned_samples", [])
            )

        self._write_manifests(
            export_dir,
            accepted_path,
            quarantine_path,
            all_entries,
            aligned_samples,
            accepted_count,
            quarantined_count,
        )
        return {
            "format": export_format,
            "accepted_records": accepted_count,
            "quarantined_records": quarantined_count,
            "aligned_samples": len(aligned_samples),
            "export_dir": str(export_dir),
            "accepted_manifest": str(accepted_path / "manifest.jsonl"),
            "quarantine_manifest": str(quarantine_path / "manifest.jsonl"),
        }

    def _write_manifests(
        self,
        export_dir: Path,
        accepted_path: Path,
        quarantine_path: Path,
        entries: list[dict[str, Any]],
        aligned_samples: list[dict[str, Any]],
        accepted_count: int,
        quarantined_count: int,
    ) -> None:
        for path, rows in (
            (export_dir / "manifest.jsonl", entries),
            (accepted_path / "manifest.jsonl", [entry for entry in entries if entry["status"] == "accepted"]),
            (quarantine_path / "manifest.jsonl", [entry for entry in entries if entry["status"] != "accepted"]),
        ):
            with path.open("w", encoding="utf-8") as handle:
                for entry in rows:
                    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        for path, rows in (
            (export_dir / "aligned_samples.jsonl", aligned_samples),
            (accepted_path / "aligned_samples.jsonl", [sample for sample in aligned_samples if sample["record_status"] == "accepted"]),
            (quarantine_path / "aligned_samples.jsonl", [sample for sample in aligned_samples if sample["record_status"] != "accepted"]),
        ):
            with path.open("w", encoding="utf-8") as handle:
                for sample in rows:
                    handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
        schema = {
            "schema_version": self.config["export"]["schema_version"],
            "encoding": "UTF-8",
            "record": {
                "record_id": "string",
                "status": ["accepted", "quarantined"],
                "modalities": "array; each item contains modality, path, metadata, lineage, qc, postprocess, annotation and sha256",
            },
            "aligned_sample": {
                "sample_id": "string",
                "episode_id": "string",
                "timestamp_ns": "integer",
                "modalities": "object keyed by modality; temporal values are linearly interpolated without extrapolation",
                "alignment_quality": "coverage score, source delta and matched/missing/interpolated modalities",
            },
            "canonical_formats": {
                "image": "PNG",
                "video": "original container",
                "audio": "WAV/mono/PCM16",
                "pointcloud": "NPZ/points",
                "text": "UTF-8 text",
                "sensor": "NPZ/timestamps_ns+values",
                "trajectory": "JSON/samples+timestamps",
            },
        }
        write_json(export_dir / "schema.json", schema)
        write_json(
            export_dir / "dataset.json",
            {
                "dataset": self.config["dataset"],
                "run_id": self.run_id,
                "records": len(entries),
                "accepted_records": accepted_count,
                "quarantined_records": quarantined_count,
                "aligned_samples": len(aligned_samples),
                "manifest": "manifest.jsonl",
                "aligned_sample_manifest": "aligned_samples.jsonl",
            },
        )

    def _anomaly(self, stage: str, asset_id: str | None, error: str, details: Any = None) -> None:
        anomaly = {"stage": stage, "asset_id": asset_id, "error": error, "details": details}
        self.anomalies.append(anomaly)
        self._event(stage, "warning", "asset_anomaly", anomaly)

    def _event(self, stage: str, level: str, event: str, details: Any = None) -> None:
        if not self.output_dir.exists():
            return
        payload = {"timestamp": utc_now(), "run_id": self.run_id, "stage": stage, "level": level, "event": event, "details": details}
        log_path = self.output_dir / "logs" / "events.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _asset_count(self) -> int:
        return sum(len(record["assets"]) for record in self.records)

    def _report(self) -> dict[str, Any]:
        total_records = len(self.records)
        accepted = sum(record.get("status") == "accepted" for record in self.records)
        quarantined = sum(record.get("status") == "quarantined" for record in self.records)
        all_assets = [asset for record in self.records for asset in record["assets"]]
        export_dir = self.output_dir / "export"
        return {
            "run_id": self.run_id,
            "status": self.status,
            "started_at": self.started_at,
            "ended_at": utc_now(),
            "elapsed_sec": round(time.monotonic() - self.start_time, 6),
            "prompt": self.prompt,
            "intent": self.intent,
            "input_dir": str(self.input_dir),
            "output_dir": str(self.output_dir),
            "confirmation": self.confirmation,
            "summary": {
                "input_records": total_records,
                "input_assets": self._asset_count(),
                "accepted_records": accepted,
                "quarantined_records": quarantined,
                "dropped_assets": sum(asset["status"] == "dropped" for asset in all_assets),
                "qc_pass_rate": self.quality_metrics["qc_pass_rate"] if self.quality_metrics else None,
                "aligned_samples": sum(len(record.get("aligned_samples", [])) for record in self.records),
                "anomalies": len(self.anomalies),
                "stage_times_sec": {stage["name"]: stage["elapsed_sec"] for stage in self.stages},
                "export_paths": {
                    "root": str(export_dir),
                    "manifest": str(export_dir / "manifest.jsonl"),
                    "aligned_samples": str(export_dir / "aligned_samples.jsonl"),
                    "accepted": str(export_dir / "accepted" / "manifest.jsonl"),
                    "quarantine": str(export_dir / "quarantine" / "manifest.jsonl"),
                } if export_dir.exists() else {},
            },
            "stages": self.stages,
            "anomalies": self.anomalies,
        }

    def _write_report(self) -> None:
        report = self._report()
        write_json(self.output_dir / "reports" / "pipeline_report.json", report)
        lines = [
            f"# 具身智能多模态流水线报告 `{report['run_id']}`",
            "",
            f"- 状态：`{report['status']}`",
            f"- 提示词：{report['prompt']}",
            f"- 输入记录：{report['summary']['input_records']}",
            f"- 质检通过记录：{report['summary']['accepted_records']}",
            f"- 隔离记录：{report['summary']['quarantined_records']}",
            f"- 质检通过率：{report['summary']['qc_pass_rate']}",
            f"- 对齐样本：{report['summary']['aligned_samples']}",
            f"- 异常数：{report['summary']['anomalies']}",
            f"- 总耗时：{report['elapsed_sec']}s",
            "",
            "| 环节 | 状态 | 输入资产 | 输出资产 | 耗时(s) | 异常数 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for stage in report["stages"]:
            lines.append(f"| {stage['name']} | {stage['status']} | {stage['input_assets']} | {stage['output_assets']} | {stage['elapsed_sec']} | {len(stage['anomalies'])} |")
        if report["confirmation"]:
            lines.extend(["", "## 待确认", "", f"`{report['confirmation']['code']}`: {report['confirmation']['message']}", "", report["confirmation"]["override"]])
        if report["anomalies"]:
            lines.extend(["", "## 异常记录", ""])
            for item in report["anomalies"]:
                lines.append(f"- `{item['stage']}` / `{item.get('asset_id')}`: {item['error']}")
        (self.output_dir / "reports" / "pipeline_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _finish(self) -> dict[str, Any]:
        self._event("pipeline", "info" if self.status == "success" else "warning", "pipeline_finished", {"status": self.status})
        self._write_report()
        return self._report()
