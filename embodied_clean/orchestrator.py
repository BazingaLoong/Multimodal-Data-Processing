from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .cleaners import process_asset
from .common import hamming, sha256_file, write_json, write_jsonl
from .config import config_hash as calculate_config_hash
from .contracts import MODALITIES, OPERATOR_VERSIONS, issue, sort_issues
from .errors import ConfigError, VerificationError
from .snapshot import freeze_input


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _event(output_root: Path, run_id: str, event: str, details: Any = None, level: str = "info") -> None:
    path = output_root / "logs" / "events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"timestamp": _now(), "run_id": run_id, "event": event, "level": level, "details": details}, ensure_ascii=False) + "\n")


def _preflight(config: dict[str, Any]) -> tuple[Path, Path]:
    input_root = Path(config["input_root"]).resolve()
    output_root = Path(config["output_root"]).resolve()
    if not input_root.is_dir():
        raise ConfigError(f"input_root 不存在: {input_root}")
    try:
        output_root.relative_to(input_root)
        raise ConfigError("output_root 不得位于 input_root 内")
    except ValueError:
        pass
    for command in ("ffmpeg", "ffprobe"):
        if shutil.which(command) is None:
            raise ConfigError(f"缺少必需命令: {command}")
    return input_root, output_root


def inspect_input(config: dict[str, Any], manifest_path: str | Path | None = None) -> dict[str, Any]:
    input_root = Path(config["input_root"]).resolve()
    manifest = Path(manifest_path).resolve() if manifest_path else None
    assets = freeze_input(input_root, manifest)
    with tempfile.TemporaryDirectory(prefix="embodied-clean-inspect-") as temporary:
        results = [process_asset(asset, config, calculate_config_hash(config), Path(temporary)) for asset in assets]
    return {
        "input_root": str(input_root),
        "assets": [
            {
                "asset_id": result["asset_id"],
                "episode_id": result["episode_id"],
                "modality": result["modality"],
                "source_uri": result["source_uri"],
                "source_checksum": result["source_checksum"],
                "structure": result["structure"],
                "issues": result["issues"],
            }
            for result in results
        ],
    }


def run_cleaning(
    config: dict[str, Any],
    manifest_path: str | Path | None = None,
    *,
    approve_critical: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    started = time.monotonic()
    stage_timings: dict[str, float] = {}
    input_root, output_root = _preflight(config)
    run_id = output_root.name or f"p3-{uuid.uuid4().hex[:8]}"
    if resume and (output_root / "clean" / "COMPLETE").is_file():
        verify_run(output_root)
        return json.loads((output_root / "reports" / "cleaning_report.json").read_text(encoding="utf-8"))
    if output_root.exists() and any(output_root.iterdir()) and not resume:
        raise ConfigError(f"输出目录非空，拒绝覆盖: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    config_digest = calculate_config_hash(config)
    manifest = Path(manifest_path).resolve() if manifest_path else None
    plan = {
        "run_id": run_id,
        "input_root": str(input_root),
        "output_root": str(output_root),
        "manifest": str(manifest) if manifest else None,
        "config_hash": config_digest,
        "modalities": list(MODALITIES),
        "operators": OPERATOR_VERSIONS,
        "processor_count": config["workers"],
        "expected_clean_root": str(output_root / "clean"),
    }
    write_json(output_root / "plan.json", plan)
    stage_timings["C00"] = round((time.monotonic() - started) * 1000, 3)
    _event(output_root, run_id, "C00_preflight_completed", plan)

    checkpoint_path = output_root / "state" / "checkpoint.json"
    if resume and checkpoint_path.is_file():
        stage_started = time.monotonic()
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("config_hash") != config_digest:
            raise ConfigError("resume 配置与 checkpoint 的 config_hash 不一致")
        assets = checkpoint["assets"]
        results = checkpoint["results"]
        for result in results:
            result["lineage"]["cache_hit"] = True
        stage_timings["C01_C10_cache"] = round((time.monotonic() - stage_started) * 1000, 3)
        _event(output_root, run_id, "C02_cache_hit", {"assets": len(results)})
    else:
        stage_started = time.monotonic()
        assets = freeze_input(input_root, manifest)
        write_jsonl(output_root / "input_snapshot.jsonl", [_snapshot_row(asset) for asset in assets])
        (output_root / "input_snapshot.COMPLETE").write_text(json.dumps({"assets": len(assets), "completed_at": _now()}), encoding="utf-8")
        _event(output_root, run_id, "C01_snapshot_completed", {"assets": len(assets)})
        _validate_batch_required_modalities(assets, config)
        stage_timings["C01_C02"] = round((time.monotonic() - stage_started) * 1000, 3)
        stage_started = time.monotonic()
        work_root = output_root / ".work" / "assets"
        work_root.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=config["workers"]) as executor:
            results = list(executor.map(lambda asset: process_asset(asset, config, config_digest, work_root), assets))
        results.sort(key=lambda item: (item["episode_id"], item["modality"], item["asset_id"]))
        _deduplicate(results, config)
        _route(results, config)
        stage_timings["C03_C10"] = round((time.monotonic() - stage_started) * 1000, 3)
        write_json(
            checkpoint_path,
            {"phase": "final", "config_hash": config_digest, "assets": assets, "results": results, "updated_at": _now()},
        )
        _event(output_root, run_id, "C03_C10_completed", {"assets": len(results)})

    if config["report"]["include_per_asset_events"]:
        for result in results:
            _event(
                output_root,
                run_id,
                "asset_cleaned",
                {"asset_id": result["asset_id"], "status": result["status"], "issues": [item["code"] for item in result["issues"]]},
            )

    episodes = _build_episode_manifest(results, config)
    batch = _evaluate_batch(results, episodes, config)
    status = "needs_confirmation" if batch["needs_confirmation"] and not approve_critical else "success"
    if status == "success":
        stage_started = time.monotonic()
        _confirm_sources_unchanged(assets)
        _publish(output_root, run_id, results, episodes)
        stage_timings["C11"] = round((time.monotonic() - stage_started) * 1000, 3)
        _event(output_root, run_id, "C11_publish_completed", {"assets": len(results), "episodes": len(episodes)})
    else:
        _event(output_root, run_id, "batch_needs_confirmation", batch, "warning")
    stage_timings["total"] = round((time.monotonic() - started) * 1000, 3)
    report = _report(run_id, status, config_digest, results, episodes, batch, output_root, stage_timings)
    _write_report(output_root, report, config)
    return report


def _snapshot_row(asset: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in asset.items() if key not in {"contract_issues", "path_safe", "declared_source_checksum"}}


def _validate_batch_required_modalities(assets: list[dict[str, Any]], config: dict[str, Any]) -> None:
    present = {asset["modality"] for asset in assets}
    required = {item for profile in config["episode_profiles"].values() for item in profile["required"]}
    missing = sorted(required - present)
    if missing:
        raise ConfigError("必需模态在整批输入中完全缺失: " + ",".join(missing))


def _deduplicate(results: list[dict[str, Any]], config: dict[str, Any]) -> None:
    group_index = 0

    def mark(canonical: dict[str, Any], duplicate: dict[str, Any], kind: str, code: str, distance: int | None = None, severity: str = "duplicate") -> None:
        nonlocal group_index
        if duplicate.get("duplicate_of"):
            return
        if not canonical.get("duplicate_group_id"):
            group_index += 1
            canonical["duplicate_group_id"] = f"duplicate-{group_index:06d}"
        duplicate.update(
            {
                "duplicate_group_id": canonical["duplicate_group_id"],
                "duplicate_of": canonical["asset_id"],
                "duplicate_kind": kind,
                "distance": distance,
            }
        )
        duplicate["issues"].append(issue(code, severity, f"与 {canonical['asset_id']} 重复", location=f"distance={distance}" if distance is not None else ""))

    candidates = [item for item in results if item.get("_candidate_path") and not any(issue_["severity"] == "fatal" for issue_ in item["issues"])]
    if config["deduplication"]["exact"]:
        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for item in candidates:
            groups.setdefault((item["modality"], item["_fingerprint_sha"]), []).append(item)
        for group in groups.values():
            ordered = sorted(group, key=lambda item: (item["episode_id"], item["asset_id"]))
            code = {
                "image": "IMAGE_DUPLICATE_EXACT", "audio": "AUDIO_DUPLICATE_EXACT",
                "text": "TEXT_DUPLICATE_EXACT", "sensor_series": "SENSOR_DUPLICATE_EXACT",
            }[ordered[0]["modality"]]
            for duplicate in ordered[1:]:
                mark(ordered[0], duplicate, "exact", code)
    if config["deduplication"]["image_near"]:
        canonical_images: list[dict[str, Any]] = []
        for item in sorted((row for row in candidates if row["modality"] == "image" and not row.get("duplicate_of")), key=lambda row: (row["episode_id"], row["asset_id"])):
            match = next((row for row in canonical_images if hamming(row["_dhash"], item["_dhash"]) <= config["image"]["near_duplicate_distance"]), None)
            if match:
                mark(match, item, "near_image", "IMAGE_DUPLICATE_NEAR", hamming(match["_dhash"], item["_dhash"]))
            else:
                canonical_images.append(item)
    if config["deduplication"]["text_near"]:
        canonical_texts: list[dict[str, Any]] = []
        for item in sorted((row for row in candidates if row["modality"] == "text" and not row.get("duplicate_of")), key=lambda row: (row["episode_id"], row["asset_id"])):
            match = None
            match_distance = None
            for row in canonical_texts:
                distance = hamming(row["_simhash"], item["_simhash"])
                if 1 - distance / 64 >= config["text"]["near_duplicate_threshold"]:
                    match, match_distance = row, distance
                    break
            if match:
                severity = "duplicate" if config["text"]["text_near_duplicate_action"] == "quarantine" else "warning"
                mark(match, item, "near_text", "TEXT_DUPLICATE_NEAR", match_distance, severity)
            else:
                canonical_texts.append(item)
    for item in results:
        item["issues"] = sort_issues(item["issues"])


def _route(results: list[dict[str, Any]], config: dict[str, Any]) -> None:
    for item in results:
        severities = {issue_["severity"] for issue_ in item["issues"]}
        if "fatal" in severities:
            item["status"] = "dropped" if config["on_error"] == "drop" else "quarantined"
        elif "reviewable" in severities:
            item["status"] = "manual_review"
        elif "duplicate" in severities:
            item["status"] = "dropped" if config["on_error"] == "drop" else "quarantined"
        elif item.get("_candidate_path") and all(item["qc"]["checks"].values()):
            item["status"] = "accepted"
        else:
            item["status"] = "quarantined"
            item["issues"].append(issue("POST_VALIDATION_FAILED", "fatal", "清洗后复检失败"))
        item["clean_checksum"] = item.get("_fingerprint_sha") if item["status"] == "accepted" else None
        failures = [issue_["code"] for issue_ in item["issues"] if issue_["severity"] in {"fatal", "reviewable", "duplicate"}]
        item["qc"]["failures"] = failures
        item["qc"]["passed"] = item["status"] == "accepted"


def _build_episode_manifest(results: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    episodes = []
    episode_ids = sorted({item["episode_id"] for item in results})
    for episode_id in episode_ids:
        rows = [item for item in results if item["episode_id"] == episode_id]
        profile_name = rows[0].get("episode_profile", "default")
        profile = config["episode_profiles"].get(profile_name)
        issues = []
        if profile is None:
            profile = {"required": [], "optional": []}
            issues.append(issue("EPISODE_PROFILE_MISSING", "reviewable", f"episode profile 不存在: {profile_name}"))
        for field, code in (
            ("clock_domain", "CLOCK_DOMAIN_CONFLICT"),
            ("robot_id", "ROBOT_ID_CONFLICT"),
            ("calibration_version", "CALIBRATION_VERSION_CONFLICT"),
        ):
            values = {row.get("metadata", {}).get(field) for row in rows if row.get("metadata", {}).get(field) is not None}
            if len(values) > 1:
                issues.append(issue(code, "reviewable", f"同一 episode 的 {field} 冲突"))
        counts = {modality: sum(row["status"] == "accepted" and row["modality"] == modality for row in rows) for modality in MODALITIES}
        required = profile["required"]
        present = {row["modality"] for row in rows}
        missing = [modality for modality in required if modality not in present]
        unavailable = [modality for modality in required if modality in present and counts[modality] == 0]
        if issues or missing:
            status = "review"
        elif unavailable:
            status = "partial"
        else:
            status = "accepted"
        episodes.append(
            {
                "episode_id": episode_id,
                "episode_profile": profile_name,
                "status": status,
                "required_modalities": required,
                "accepted_assets_by_modality": counts,
                "missing_required_modalities": missing,
                "unavailable_required_modalities": unavailable,
                "issues": sort_issues(issues),
            }
        )
    return episodes


def _evaluate_batch(results: list[dict[str, Any]], episodes: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    total = max(len(results), 1)
    episode_total = max(len(episodes), 1)
    asset_failure_rate = sum(item["status"] in {"quarantined", "dropped"} for item in results) / total
    review_ratio = sum(item["status"] == "manual_review" for item in results) / total
    episode_failure_rate = sum(item["status"] != "accepted" for item in episodes) / episode_total
    thresholds = config["batch"]
    triggers = []
    if asset_failure_rate > thresholds["max_asset_failure_rate"]:
        triggers.append("max_asset_failure_rate")
    if episode_failure_rate > thresholds["max_episode_failure_rate"]:
        triggers.append("max_episode_failure_rate")
    if review_ratio > thresholds["pause_on_review_ratio"]:
        triggers.append("pause_on_review_ratio")
    return {
        "asset_failure_rate": round(asset_failure_rate, 6),
        "episode_failure_rate": round(episode_failure_rate, 6),
        "review_ratio": round(review_ratio, 6),
        "thresholds": thresholds,
        "triggers": triggers,
        "needs_confirmation": bool(triggers),
    }


def _confirm_sources_unchanged(assets: list[dict[str, Any]]) -> None:
    for asset in assets:
        if asset.get("path_safe") and asset.get("source_checksum") and sha256_file(Path(asset["source_uri"])) != asset["source_checksum"]:
            raise ConfigError(f"发布前发现源文件变化: {asset['source_uri']}")


def _public_result(item: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in item.items() if not key.startswith("_")}


def _publish(output_root: Path, run_id: str, results: list[dict[str, Any]], episodes: list[dict[str, Any]]) -> None:
    final_root = output_root / "clean"
    if final_root.exists():
        raise ConfigError(f"clean 输出已存在，拒绝覆盖: {final_root}")
    staging = output_root / f".clean-staging-{run_id}"
    if staging.exists():
        shutil.rmtree(staging)
    for name in ("accepted", "quarantine", "review"):
        (staging / name).mkdir(parents=True)
    for item in results:
        if item["status"] != "accepted":
            continue
        source = Path(item["_candidate_path"])
        destination = staging / "accepted" / "assets" / item["asset_id"] / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        if sha256_file(destination) != item["clean_checksum"]:
            raise ConfigError(f"发布资产校验和不一致: {item['asset_id']}")
        item["clean_uri"] = (Path("clean") / destination.relative_to(staging)).as_posix()
    accepted = [_public_result(item) for item in results if item["status"] == "accepted"]
    quarantine = [_public_result(item) for item in results if item["status"] in {"quarantined", "dropped"}]
    review = [_public_result(item) for item in results if item["status"] == "manual_review"]
    write_jsonl(staging / "accepted" / "manifest.jsonl", accepted)
    write_jsonl(staging / "quarantine" / "manifest.jsonl", quarantine)
    write_jsonl(staging / "review" / "manifest.jsonl", review)
    write_jsonl(staging / "episode_manifest.jsonl", episodes)
    (staging / "COMPLETE").write_text(json.dumps({"run_id": run_id, "completed_at": _now()}), encoding="utf-8")
    os.replace(staging, final_root)
    work = output_root / ".work"
    if work.exists():
        shutil.rmtree(work)


def _report(
    run_id: str,
    status: str,
    config_digest: str,
    results: list[dict[str, Any]],
    episodes: list[dict[str, Any]],
    batch: dict[str, Any],
    output_root: Path,
    stage_timings: dict[str, float],
) -> dict[str, Any]:
    issue_counts = Counter(issue_["code"] for item in results for issue_ in item["issues"])
    duplicate_assets = sum(bool(item.get("duplicate_of")) for item in results)
    return {
        "run_id": run_id,
        "status": status,
        "config_hash": config_digest,
        "operator_versions": OPERATOR_VERSIONS,
        "input": {"assets": len(results), "episodes": len(episodes)},
        "output": {
            "accepted": sum(item["status"] == "accepted" for item in results),
            "quarantined": sum(item["status"] == "quarantined" for item in results),
            "manual_review": sum(item["status"] == "manual_review" for item in results),
            "dropped": sum(item["status"] == "dropped" for item in results),
        },
        "issues_by_code": dict(sorted(issue_counts.items())),
        "duplicates": {"groups": len({item.get("duplicate_group_id") for item in results if item.get("duplicate_group_id")}), "assets": duplicate_assets},
        "batch": batch,
        "stage_timings_ms": stage_timings,
        "failures": [
            {"asset_id": item["asset_id"], "status": item["status"], "issues": item["qc"]["failures"]}
            for item in results if item["status"] != "accepted"
        ],
        "paths": {
            "accepted_manifest": "clean/accepted/manifest.jsonl",
            "quarantine_manifest": "clean/quarantine/manifest.jsonl",
            "review_manifest": "clean/review/manifest.jsonl",
            "episode_manifest": "clean/episode_manifest.jsonl",
        },
        "run_root": str(output_root),
    }


def _write_report(output_root: Path, report: dict[str, Any], config: dict[str, Any]) -> None:
    if config["report"]["json"]:
        write_json(output_root / "reports" / "cleaning_report.json", report)
    if config["report"]["markdown"]:
        lines = [
            f"# P3 数据清洗报告 `{report['run_id']}`", "",
            f"- 状态：`{report['status']}`",
            f"- 输入资产：{report['input']['assets']}",
            f"- accepted：{report['output']['accepted']}",
            f"- quarantine：{report['output']['quarantined']}",
            f"- manual_review：{report['output']['manual_review']}",
            f"- dropped：{report['output']['dropped']}",
            f"- 重复资产：{report['duplicates']['assets']}",
            f"- 批次门控：{', '.join(report['batch']['triggers']) or '无'}", "", "## 问题统计", "",
        ]
        lines.extend(f"- `{code}`: {count}" for code, count in report["issues_by_code"].items())
        path = output_root / "reports" / "cleaning_report.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_run(run_root: str | Path) -> dict[str, Any]:
    root = Path(run_root).resolve()
    clean = root / "clean"
    if not (clean / "COMPLETE").is_file():
        raise VerificationError("run 缺少 clean/COMPLETE，未完成原子发布")
    manifests = {
        "accepted": clean / "accepted" / "manifest.jsonl",
        "quarantine": clean / "quarantine" / "manifest.jsonl",
        "review": clean / "review" / "manifest.jsonl",
    }
    rows_by_status = {name: _read_jsonl(path) for name, path in manifests.items()}
    expected_statuses = {"accepted": {"accepted"}, "quarantine": {"quarantined", "dropped"}, "review": {"manual_review"}}
    seen_asset_ids = set()
    for name, rows in rows_by_status.items():
        for row in rows:
            if row.get("status") not in expected_statuses[name]:
                raise VerificationError(f"资产状态位于错误 manifest: {row.get('asset_id')}")
            if row.get("asset_id") in seen_asset_ids:
                raise VerificationError(f"资产出现在多个 manifest: {row.get('asset_id')}")
            seen_asset_ids.add(row.get("asset_id"))
    for row in [item for rows in rows_by_status.values() for item in rows]:
        source = Path(row["source_uri"])
        if source.is_file() and row.get("source_checksum") and sha256_file(source) != row["source_checksum"]:
            raise VerificationError(f"源资产 checksum 不一致: {row['asset_id']}")
        if row["status"] == "accepted":
            target = (root / row["clean_uri"]).resolve()
            try:
                target.relative_to(clean)
            except ValueError as exc:
                raise VerificationError(f"clean_uri 越界: {row['asset_id']}") from exc
            if not target.is_file() or sha256_file(target) != row["clean_checksum"]:
                raise VerificationError(f"清洗资产 checksum 不一致: {row['asset_id']}")
            if not all(key in row for key in ("clean_uri", "clean_checksum", "qc", "issues", "lineage")):
                raise VerificationError(f"accepted manifest 字段不完整: {row['asset_id']}")
    episodes = _read_jsonl(clean / "episode_manifest.jsonl")
    accepted = rows_by_status["accepted"]
    for episode in episodes:
        expected = {
            modality: sum(row["episode_id"] == episode["episode_id"] and row["modality"] == modality for row in accepted)
            for modality in MODALITIES
        }
        if expected != episode["accepted_assets_by_modality"]:
            raise VerificationError(f"episode_manifest 计数不一致: {episode['episode_id']}")
    return {
        "status": "verified",
        "run_root": str(root),
        "assets": sum(len(rows) for rows in rows_by_status.values()),
        "episodes": len(episodes),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise VerificationError(f"manifest 缺失: {path}")
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except json.JSONDecodeError as exc:
        raise VerificationError(f"manifest JSON 损坏: {path}: {exc}") from exc
