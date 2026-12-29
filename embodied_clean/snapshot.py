from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .common import detect_mime, safe_identifier, sha256_file
from .contracts import MODALITIES, issue
from .errors import ConfigError


ASSET_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")


def freeze_input(input_root: Path, manifest_path: Path | None = None) -> list[dict[str, Any]]:
    if not input_root.is_dir():
        raise ConfigError(f"input_root 不存在或不是目录: {input_root}")
    assets = _from_manifest(input_root, manifest_path) if manifest_path else _from_directory(input_root)
    if not assets:
        raise ConfigError("输入中没有发现资产")
    seen_ids: set[str] = set()
    seen_paths: dict[str, str] = {}
    for asset in assets:
        asset_id = asset["asset_id"]
        if not ASSET_ID_PATTERN.fullmatch(asset_id):
            raise ConfigError(f"asset_id 含非法字符: {asset_id}")
        if asset_id in seen_ids:
            raise ConfigError(f"ASSET_ID_DUPLICATE: {asset_id}")
        seen_ids.add(asset_id)
        source = asset["source_uri"]
        if source in seen_paths and seen_paths[source] != asset["modality"]:
            raise ConfigError(f"同一路径被声明为多个模态: {source}")
        seen_paths[source] = asset["modality"]
        path = Path(source)
        if asset["path_safe"] and path.is_file():
            before = path.stat()
            checksum = sha256_file(path)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ConfigError(f"扫描期间源文件发生变化: {path}")
            asset.update({"source_checksum": checksum, "size_bytes": after.st_size, "mtime_ns": after.st_mtime_ns, "mime": detect_mime(path)})
        else:
            asset.update({"source_checksum": None, "size_bytes": None, "mtime_ns": None, "mime": None})
    return sorted(assets, key=lambda item: (item["episode_id"], item["modality"], item["asset_id"], item["source_uri"]))


def _from_manifest(input_root: Path, manifest_path: Path | None) -> list[dict[str, Any]]:
    if manifest_path is None or not manifest_path.is_file():
        raise ConfigError(f"input manifest 不存在: {manifest_path}")
    assets = []
    for line_no, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"input manifest 第 {line_no} 行不是合法 JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigError(f"input manifest 第 {line_no} 行必须是对象")
        if not isinstance(raw.get("asset_id"), str) or not raw["asset_id"]:
            raise ConfigError(f"input manifest 第 {line_no} 行缺少 asset_id")
        if not isinstance(raw.get("source_uri"), str) or not raw["source_uri"]:
            raise ConfigError(f"input manifest 第 {line_no} 行缺少 source_uri")
        if not isinstance(raw.get("metadata", {}), dict):
            raise ConfigError(f"input manifest 第 {line_no} 行 metadata 必须是对象")
        for key in ("timestamp_start_ns", "timestamp_end_ns"):
            if key in raw and (not isinstance(raw[key], int) or isinstance(raw[key], bool) or raw[key] < 0):
                raise ConfigError(f"input manifest 第 {line_no} 行 {key} 必须是非负整数纳秒")
        raw_path = Path(raw["source_uri"])
        resolved = (input_root / raw_path).resolve() if not raw_path.is_absolute() else raw_path.resolve()
        try:
            resolved.relative_to(input_root)
            path_safe = True
        except ValueError:
            path_safe = False
        episode_id = raw.get("episode_id")
        contract_issues = []
        if not isinstance(episode_id, str) or not episode_id:
            episode_id = "__missing_episode__"
            contract_issues.append(issue("EPISODE_ID_MISSING", "reviewable", "episode_id 为空"))
        assets.append(
            {
                "schema_version": "p3-raw-v1",
                "asset_id": raw["asset_id"],
                "episode_id": episode_id,
                "modality": raw.get("modality", ""),
                "source_uri": str(resolved),
                "declared_source_checksum": raw.get("source_checksum"),
                "timestamp_start_ns": raw.get("timestamp_start_ns"),
                "timestamp_end_ns": raw.get("timestamp_end_ns"),
                "episode_profile": raw.get("episode_profile", "default"),
                "metadata": raw.get("metadata", {}),
                "path_safe": path_safe,
                "contract_issues": contract_issues,
            }
        )
    return assets


def _from_directory(input_root: Path) -> list[dict[str, Any]]:
    assets = []
    for episode_dir in sorted(path for path in input_root.iterdir() if path.is_dir() and path.name.startswith("episode_") and not path.name.startswith(".")):
        for modality in MODALITIES:
            modality_dir = episode_dir / modality
            if not modality_dir.is_dir():
                continue
            for path in sorted(modality_dir.iterdir()):
                if not path.is_file() or path.name.startswith(".") or path.name.endswith((".tmp", "~")):
                    continue
                relative = path.relative_to(input_root).as_posix()
                resolved = path.resolve()
                try:
                    resolved.relative_to(input_root)
                    path_safe = True
                except ValueError:
                    path_safe = False
                assets.append(
                    {
                        "schema_version": "p3-raw-v1",
                        "asset_id": safe_identifier(relative),
                        "episode_id": episode_dir.name,
                        "modality": modality,
                        "source_uri": str(resolved),
                        "declared_source_checksum": None,
                        "timestamp_start_ns": None,
                        "timestamp_end_ns": None,
                        "episode_profile": "default",
                        "metadata": {},
                        "path_safe": path_safe,
                        "contract_issues": [],
                    }
                )
    return assets
