from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from PIL import Image

from embodied_clean.common import sha256_file
from embodied_clean import cleaners
from embodied_clean.config import load_config
from embodied_clean.errors import ConfigError, VerificationError
from embodied_clean.orchestrator import run_cleaning, verify_run


def _write_wav(path: Path) -> None:
    samples = np.zeros(1600, dtype="<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(samples.tobytes())


def _fixture(root: Path) -> tuple[Path, Path, list[dict]]:
    raw = root / "raw"
    raw.mkdir()
    image = np.indices((64, 64)).sum(axis=0).astype(np.uint8)
    Image.fromarray(image).save(raw / "image.png")
    _write_wav(raw / "instruction.wav")
    (raw / "instruction.txt").write_text("抓取红色方块", encoding="utf-8")
    (raw / "joints.csv").write_text(
        "timestamp_ns,joint_position,joint_velocity,joint_effort\n"
        "0,0.0,0.0,0.0\n20000000,0.1,0.2,0.3\n40000000,0.2,0.3,0.4\n",
        encoding="utf-8",
    )
    units = {"timestamp_ns": "ns", "joint_position": "rad", "joint_velocity": "rad/s", "joint_effort": "Nm"}
    rows = [
        {"asset_id": "ep_image", "episode_id": "ep001", "modality": "image", "source_uri": "image.png"},
        {"asset_id": "ep_audio", "episode_id": "ep001", "modality": "audio", "source_uri": "instruction.wav", "timestamp_start_ns": 0},
        {"asset_id": "ep_text", "episode_id": "ep001", "modality": "text", "source_uri": "instruction.txt"},
        {
            "asset_id": "ep_sensor", "episode_id": "ep001", "modality": "sensor_series", "source_uri": "joints.csv",
            "metadata": {"profile_id": "joint_v1", "units": units, "clock_domain": "ptp", "robot_id": "arm01", "calibration_version": "v1"},
        },
    ]
    manifest = raw / "input_manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return raw, manifest, rows


def _config(raw: Path, run: Path) -> dict:
    config = load_config(None, {"input_root": str(raw), "output_root": str(run)})
    config["batch"] = {"max_asset_failure_rate": 1.0, "max_episode_failure_rate": 1.0, "pause_on_review_ratio": 1.0}
    return config


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_healthy_four_modal_is_accepted_and_verified() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        raw, manifest, _ = _fixture(root)
        before = {path.name: sha256_file(path) for path in raw.iterdir() if path.is_file()}
        report = run_cleaning(_config(raw, root / "run"), manifest)
        assert report["status"] == "success"
        assert report["output"] == {"accepted": 4, "quarantined": 0, "manual_review": 0, "dropped": 0}
        assert verify_run(root / "run")["assets"] == 4
        assert all((root / "run" / "clean" / name / "manifest.jsonl").is_file() for name in ("accepted", "quarantine", "review"))
        accepted = _read(root / "run" / "clean" / "accepted" / "manifest.jsonl")
        assert all(item["clean_uri"] and item["clean_checksum"] and item["qc"]["passed"] for item in accepted)
        sensor = next(item for item in accepted if item["modality"] == "sensor_series")
        table = pq.read_table(root / "run" / sensor["clean_uri"])
        assert table.num_rows == 3
        assert sensor["qc"]["metrics"]["interpolated_rows"] == 0
        assert before == {path.name: sha256_file(path) for path in raw.iterdir() if path.is_file()}


def test_corrupt_image_is_quarantined_without_blocking_other_assets() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        raw, manifest, _ = _fixture(root)
        (raw / "image.png").write_bytes(b"\x89PNG\r\n\x1a\ntruncated")
        report = run_cleaning(_config(raw, root / "run"), manifest)
        assert report["output"]["quarantined"] == 1
        assert report["output"]["accepted"] == 3
        quarantined = _read(root / "run" / "clean" / "quarantine" / "manifest.jsonl")
        assert quarantined[0]["qc"]["failures"] == ["IMAGE_TRUNCATED"]


def test_exact_and_near_duplicate_images_are_not_deleted() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        raw, manifest, rows = _fixture(root)
        shutil.copy2(raw / "image.png", raw / "image-copy.png")
        image = np.asarray(Image.open(raw / "image.png")).copy()
        image[0, 0] ^= 1
        Image.fromarray(image).save(raw / "image-near.png")
        rows.extend(
            [
                {"asset_id": "ep_image_copy", "episode_id": "ep001", "modality": "image", "source_uri": "image-copy.png"},
                {"asset_id": "ep_image_near", "episode_id": "ep001", "modality": "image", "source_uri": "image-near.png"},
            ]
        )
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        report = run_cleaning(_config(raw, root / "run"), manifest)
        assert report["duplicates"]["assets"] == 2
        assert (raw / "image-copy.png").is_file() and (raw / "image-near.png").is_file()
        duplicate_codes = {code for row in _read(root / "run" / "clean" / "quarantine" / "manifest.jsonl") for code in row["qc"]["failures"]}
        assert duplicate_codes == {"IMAGE_DUPLICATE_EXACT", "IMAGE_DUPLICATE_NEAR"}


def test_text_bom_control_and_gb18030_are_repaired_without_semantic_rewrite() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        raw, manifest, rows = _fixture(root)
        (raw / "instruction.txt").write_bytes(b"\xef\xbb\xbfhello\x00world")
        (raw / "gb.txt").write_bytes("向左移动".encode("gb18030"))
        rows.append({"asset_id": "ep_text_gb", "episode_id": "ep001", "modality": "text", "source_uri": "gb.txt"})
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        report = run_cleaning(_config(raw, root / "run"), manifest)
        assert report["output"]["accepted"] == 5
        accepted = _read(root / "run" / "clean" / "accepted" / "manifest.jsonl")
        repaired = next(item for item in accepted if item["asset_id"] == "ep_text")
        assert {repair["code"] for repair in repaired["repairs"]} == {"TEXT_REMOVE_BOM", "TEXT_REMOVE_CONTROL_CHARS"}
        assert (root / "run" / repaired["clean_uri"]).read_text(encoding="utf-8") == "helloworld"
        gb = next(item for item in accepted if item["asset_id"] == "ep_text_gb")
        assert (root / "run" / gb["clean_uri"]).read_text(encoding="utf-8") == "向左移动"
        assert "TEXT_TRANSCODE_UTF8" in {repair["code"] for repair in gb["repairs"]}


def test_sensor_identical_duplicate_and_optional_nonfinite_are_repaired_without_interpolation() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        raw, manifest, _ = _fixture(root)
        (raw / "joints.csv").write_text(
            "timestamp_ns,joint_position,joint_velocity,joint_effort\n"
            "0,0.0,0.0,0.0\n0,0.0,0.0,0.0\n20000000,0.1,inf,0.3\n",
            encoding="utf-8",
        )
        run_cleaning(_config(raw, root / "run"), manifest)
        sensor = next(item for item in _read(root / "run" / "clean" / "accepted" / "manifest.jsonl") if item["modality"] == "sensor_series")
        assert {repair["code"] for repair in sensor["repairs"]} == {"SENSOR_DROP_IDENTICAL_DUPLICATE_ROWS", "SENSOR_NULL_OPTIONAL_NONFINITE"}
        table = pq.read_table(root / "run" / sensor["clean_uri"])
        assert table.num_rows == 2
        assert table["joint_velocity"].to_pylist() == [0.0, None]
        assert table["joint_velocity_valid"].to_pylist() == [True, False]
        assert sensor["qc"]["metrics"]["interpolated_rows"] == 0


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        ("0,0.0,0.0,0.0\n0,0.1,0.0,0.0\n", "SENSOR_TIMESTAMP_DUPLICATE_CONFLICT"),
        ("20000000,0.0,0.0,0.0\n0,0.1,0.0,0.0\n", "SENSOR_TIMESTAMP_NON_MONOTONIC"),
        ("0,nan,0.0,0.0\n20000000,0.1,0.0,0.0\n", "SENSOR_NONFINITE_REQUIRED"),
    ],
)
def test_sensor_failure_routes(rows: str, expected: str) -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        raw, manifest, _ = _fixture(root)
        (raw / "joints.csv").write_text("timestamp_ns,joint_position,joint_velocity,joint_effort\n" + rows, encoding="utf-8")
        run_cleaning(_config(raw, root / "run"), manifest)
        manifests = [
            root / "run" / "clean" / "quarantine" / "manifest.jsonl",
            root / "run" / "clean" / "review" / "manifest.jsonl",
        ]
        sensor = next(row for path in manifests for row in _read(path) if row["modality"] == "sensor_series")
        assert expected in sensor["qc"]["failures"]


def test_duplicate_asset_id_is_a_run_error() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        raw, manifest, rows = _fixture(root)
        rows.append({"asset_id": "ep_image", "episode_id": "ep002", "modality": "text", "source_uri": "instruction.txt"})
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        with pytest.raises(ConfigError, match="ASSET_ID_DUPLICATE"):
            run_cleaning(_config(raw, root / "run"), manifest)


def test_review_gate_can_resume_from_checkpoint_and_publish() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        raw, manifest, rows = _fixture(root)
        rows[1].pop("timestamp_start_ns")
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        config = _config(raw, root / "run")
        config["batch"]["pause_on_review_ratio"] = 0.0
        first = run_cleaning(config, manifest)
        assert first["status"] == "needs_confirmation"
        assert not (root / "run" / "clean").exists()
        resumed = run_cleaning(config, manifest, approve_critical=True, resume=True)
        assert resumed["status"] == "success"
        audio = next(item for item in _read(root / "run" / "clean" / "review" / "manifest.jsonl") if item["modality"] == "audio")
        assert audio["lineage"]["cache_hit"] is True


def test_verify_run_detects_tampered_clean_asset_and_output_cannot_be_overwritten() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        raw, manifest, _ = _fixture(root)
        config = _config(raw, root / "run")
        run_cleaning(config, manifest)
        with pytest.raises(ConfigError, match="非空"):
            run_cleaning(config, manifest)
        accepted = _read(root / "run" / "clean" / "accepted" / "manifest.jsonl")
        target = root / "run" / accepted[0]["clean_uri"]
        target.write_bytes(target.read_bytes() + b"tamper")
        with pytest.raises(VerificationError, match="checksum"):
            verify_run(root / "run")


def test_unknown_config_field_is_rejected() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "bad.json"
        path.write_text(json.dumps({"unknown": True}), encoding="utf-8")
        with pytest.raises(ConfigError, match="未知配置字段"):
            load_config(path, require_paths=False)


def test_audio_without_stream_and_reversed_timestamps_are_routed() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        raw, manifest, rows = _fixture(root)
        video = raw / "video-only.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=32x32:rate=1", "-t", "1", "-an", "-c:v", "mpeg4", str(video)],
            check=True,
        )
        rows[1]["source_uri"] = "video-only.mp4"
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        run_cleaning(_config(raw, root / "no-stream"), manifest)
        audio = next(row for row in _read(root / "no-stream" / "clean" / "quarantine" / "manifest.jsonl") if row["modality"] == "audio")
        assert audio["qc"]["failures"] == ["AUDIO_STREAM_MISSING"]

        rows[1]["source_uri"] = "instruction.wav"
        rows[1]["metadata"] = {"segments": [{"start_ns": 10, "end_ns": 20}, {"start_ns": 5, "end_ns": 6}]}
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        run_cleaning(_config(raw, root / "reversed"), manifest)
        audio = next(row for row in _read(root / "reversed" / "clean" / "quarantine" / "manifest.jsonl") if row["modality"] == "audio")
        assert audio["qc"]["failures"] == ["AUDIO_TIMESTAMP_NON_MONOTONIC"]


def test_unknown_text_encoding_and_replacement_character_are_not_accepted() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        raw, manifest, _ = _fixture(root)
        (raw / "instruction.txt").write_bytes(b"\xff\xff\xff")
        run_cleaning(_config(raw, root / "unknown"), manifest)
        text = next(row for row in _read(root / "unknown" / "clean" / "quarantine" / "manifest.jsonl") if row["modality"] == "text")
        assert text["qc"]["failures"] == ["TEXT_ENCODING_UNKNOWN"]

        (raw / "instruction.txt").write_text("内容\ufffd损坏", encoding="utf-8")
        run_cleaning(_config(raw, root / "replacement"), manifest)
        text = next(row for row in _read(root / "replacement" / "clean" / "review" / "manifest.jsonl") if row["modality"] == "text")
        assert text["qc"]["failures"] == ["TEXT_REPLACEMENT_CHAR"]


def test_sensor_profile_units_physical_limits_and_gaps_are_explicit() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        raw, manifest, rows = _fixture(root)
        rows[3]["metadata"].pop("units")
        (raw / "joints.csv").write_text(
            "timestamp_ns,joint_position,joint_velocity,joint_effort\n0,0.0,0.0,0.0\n100000000,4.0,0.0,0.0\n",
            encoding="utf-8",
        )
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        run_cleaning(_config(raw, root / "run"), manifest)
        sensor = next(row for row in _read(root / "run" / "clean" / "review" / "manifest.jsonl") if row["modality"] == "sensor_series")
        assert {item["code"] for item in sensor["issues"]} == {"SENSOR_UNIT_MISSING", "SENSOR_PHYSICAL_LIMIT", "SENSOR_GAP"}


def test_path_escape_checksum_mismatch_and_missing_file_are_quarantined() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        raw, manifest, rows = _fixture(root)
        outside = root / "outside.png"
        shutil.copy2(raw / "image.png", outside)
        rows[0]["source_uri"] = "../outside.png"
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        run_cleaning(_config(raw, root / "escaped"), manifest)
        escaped = next(row for row in _read(root / "escaped" / "clean" / "quarantine" / "manifest.jsonl") if row["modality"] == "image")
        assert escaped["qc"]["failures"] == ["PATH_OUT_OF_ROOT"]

        rows[0]["source_uri"] = "image.png"
        rows[0]["source_checksum"] = "sha256:" + "0" * 64
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        run_cleaning(_config(raw, root / "checksum"), manifest)
        mismatch = next(row for row in _read(root / "checksum" / "clean" / "quarantine" / "manifest.jsonl") if row["modality"] == "image")
        assert mismatch["qc"]["failures"] == ["CHECKSUM_MISMATCH"]

        rows[0].pop("source_checksum")
        rows[0]["source_uri"] = "missing.png"
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        run_cleaning(_config(raw, root / "missing"), manifest)
        missing = next(row for row in _read(root / "missing" / "clean" / "quarantine" / "manifest.jsonl") if row["modality"] == "image")
        assert missing["qc"]["failures"] == ["FILE_NOT_FOUND"]


def test_episode_conflict_and_batch_wide_required_modality_missing() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        raw, manifest, rows = _fixture(root)
        rows[0]["metadata"] = {"robot_id": "arm-a"}
        rows[2]["metadata"] = {"robot_id": "arm-b"}
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        run_cleaning(_config(raw, root / "conflict"), manifest)
        episode = _read(root / "conflict" / "clean" / "episode_manifest.jsonl")[0]
        assert episode["status"] == "review"
        assert episode["issues"][0]["code"] == "ROBOT_ID_CONFLICT"

        rows = [row for row in rows if row["modality"] != "sensor_series"]
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        with pytest.raises(ConfigError, match="整批输入中完全缺失"):
            run_cleaning(_config(raw, root / "missing-required"), manifest)


def test_transient_io_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        raw, manifest, _ = _fixture(root)
        original = cleaners._clean_text
        calls = {"count": 0}

        def flaky(*args, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                error = OSError("temporary")
                error.errno = 11
                raise error
            return original(*args, **kwargs)

        monkeypatch.setattr(cleaners, "_clean_text", flaky)
        run_cleaning(_config(raw, root / "run"), manifest)
        text = next(row for row in _read(root / "run" / "clean" / "accepted" / "manifest.jsonl") if row["modality"] == "text")
        assert text["lineage"]["attempts"] == 2
