from __future__ import annotations

import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
from PIL import Image

from embodied_pipeline.config import apply_overrides, load_config
from embodied_pipeline.intent import parse_intent
from embodied_pipeline.pipeline import Pipeline


def make_episode(root: Path, text: str | None = None) -> Path:
    episode = root / "episode_001"
    episode.mkdir(parents=True)
    values = np.indices((96, 128)).sum(axis=0) % 255
    Image.fromarray(values.astype(np.uint8), mode="L").convert("RGB").save(episode / "image.png")
    (episode / "instruction.txt").write_text(text if text is not None else "向前移动两米", encoding="utf-8")
    times = np.arange(0, 1.01, 0.1)
    samples = np.column_stack([times, np.sin(times), np.cos(times)])
    (episode / "motion.traj.json").write_text(
        json.dumps({"timestamps": times.tolist(), "samples": samples.tolist()}),
        encoding="utf-8",
    )
    np.savetxt(episode / "cloud.xyz", np.random.default_rng(7).normal(size=(50, 3)))
    return episode


def make_audio_sensor_episode(root: Path) -> None:
    root.mkdir(parents=True)
    sample_rate = 16000
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    samples = (np.sin(2 * np.pi * 440 * time) * 0.2 * 32767).astype("<i2")
    with wave.open(str(root / "command.wav"), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.tobytes())
    (root / "instruction.txt").write_text("抓取红色方块", encoding="utf-8")
    (root / "arm.sensor.json").write_text(
        json.dumps(
            {
                "timestamps_ns": [index * 100_000_000 for index in range(11)],
                "values": [[index * 0.1, index * 0.2] for index in range(11)],
                "fields": ["joint_1", "joint_2"],
                "units": ["rad", "rad"],
            }
        ),
        encoding="utf-8",
    )
    (root / "manifest.jsonl").write_text(
        json.dumps(
            {
                "record_id": "episode_audio_sensor_001",
                "robot_id": "robot_demo",
                "embodiment_type": "arm_2dof",
                "task_instruction": "抓取红色方块",
                "start_time_ns": 0,
                "timebase": "monotonic_ns",
                "modalities": {
                    "audio": [{"path": "command.wav", "timestamp_start_ns": 0}],
                    "text": [{"path": "instruction.txt", "timestamp_start_ns": 0, "timestamp_end_ns": 1_000_000_000}],
                    "sensor": ["arm.sensor.json"],
                },
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


class PipelineTests(unittest.TestCase):
    def test_full_pipeline_exports_annotated_multimodal_data(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_episode(root / "input")
            config = apply_overrides(load_config(), ["parameters.image.min_sharpness=1", "pipeline.max_quality_failure_rate=1.0"])
            report = Pipeline(root / "input", root / "run", config, "清洗、质检、标注图像文本点云轨迹，对齐并导出").run()
            self.assertEqual(report["status"], "success")
            self.assertEqual(report["summary"]["accepted_records"], 1)
            self.assertEqual([stage["name"] for stage in report["stages"]], ["ingest", "clean", "quality", "annotate", "align", "export"])
            manifest = root / "run" / "export" / "accepted" / "manifest.jsonl"
            entry = json.loads(manifest.read_text(encoding="utf-8").strip())
            self.assertEqual({asset["modality"] for asset in entry["modalities"]}, {"image", "text", "pointcloud", "trajectory"})
            self.assertTrue(all(asset["annotation"]["model"] == "rule_v1" for asset in entry["modalities"]))
            self.assertEqual(entry["alignment"]["status"], "partial")
            self.assertEqual(len(entry["alignment"]["missing_timestamp_assets"]), 3)
            self.assertGreater(entry["alignment"]["sample_count"], 0)
            self.assertTrue((root / "run" / "export" / "accepted" / "aligned_samples.jsonl").is_file())
            self.assertTrue((root / "run" / "reports" / "pipeline_report.json").is_file())

    def test_bad_qc_stops_before_annotation(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_episode(root / "input", text="")
            config = apply_overrides(load_config(), ["parameters.image.min_sharpness=1", "pipeline.max_quality_failure_rate=0.0"])
            report = Pipeline(root / "input", root / "run", config, "执行完整流程").run()
            self.assertEqual(report["status"], "needs_confirmation")
            self.assertEqual(report["confirmation"]["code"], "QC_FAILURE_RATE_EXCEEDED")
            self.assertFalse((root / "run" / "export").exists())

    def test_missing_operator_requires_confirmation_then_quarantines(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_episode(root / "input")
            config = apply_overrides(load_config(), ["operators.clean.image=not_installed"])
            paused = Pipeline(root / "input", root / "paused", config).run()
            self.assertEqual(paused["status"], "needs_confirmation")
            self.assertEqual(paused["confirmation"]["code"], "MISSING_OPERATOR")
            continued = Pipeline(root / "input", root / "continued", config, approve_critical=True).run()
            self.assertEqual(continued["status"], "success")
            self.assertEqual(continued["summary"]["accepted_records"], 0)

    def test_prompt_maps_stages_and_modalities(self) -> None:
        config = load_config()
        intent = parse_intent("只清洗图像和轨迹，跳过质检，然后导出", config)
        self.assertEqual(intent["requested_stages"], ["clean", "export"])
        self.assertEqual(intent["effective_stages"], ["clean", "export"])
        self.assertEqual(intent["modalities"], ["image", "trajectory"])
        align_intent = parse_intent("对齐传感器并导出", config)
        self.assertEqual(align_intent["effective_stages"], ["clean", "quality", "align", "export"])
        postprocess_intent = parse_intent("对轨迹做动作平滑和无效片段裁剪", config)
        self.assertEqual(postprocess_intent["effective_stages"], ["clean", "quality", "postprocess"])

    def test_trajectory_postprocess_crops_events_and_preserves_lineage(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            episode = make_episode(root / "input")
            (episode / "motion.traj.json").write_text(
                json.dumps(
                    {
                        "timestamps": [0.0, 1.0, 2.0, 3.0],
                        "samples": [[0.0], [0.1], [5.0], [5.1]],
                    }
                ),
                encoding="utf-8",
            )
            config = apply_overrides(
                load_config(),
                [
                    "parameters.trajectory.max_step_m=10",
                    "postprocessing.trajectory.action_indices=[0]",
                    "postprocessing.trajectory.step_limits=1.0",
                    "postprocessing.trajectory.padding_before_ms=0",
                    "postprocessing.trajectory.padding_after_ms=0",
                    "postprocessing.trajectory.min_valid_duration_sec=0",
                    "postprocessing.trajectory.smoothing_alpha=0.5",
                ],
            )
            report = Pipeline(root / "input", root / "run", config, "后处理轨迹并导出").run()
            self.assertEqual(report["status"], "success")
            self.assertEqual([stage["name"] for stage in report["stages"]], ["ingest", "clean", "quality", "postprocess", "export"])
            entry = json.loads((root / "run" / "export" / "accepted" / "manifest.jsonl").read_text(encoding="utf-8"))
            trajectory = entry["modalities"][0]
            self.assertEqual(trajectory["postprocess"]["crop"]["cropped_sample_count"], 1)
            self.assertEqual(trajectory["lineage"]["operator_chain"], ["trajectory_array_v1", "trajectory_postprocess_v1"])
            derived = json.loads((root / "run" / "export" / "accepted" / trajectory["path"]).read_text(encoding="utf-8"))
            self.assertEqual(derived["source_indices"], [0, 1, 3])
            self.assertEqual(derived["segment_ids"], [0, 0, 1])

    def test_audio_sensor_episode_exports_lineage_and_episode_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_audio_sensor_episode(root / "input")
            config = apply_overrides(load_config(), ["pipeline.max_quality_failure_rate=1.0", "alignment.target_hz=20"])
            report = Pipeline(root / "input", root / "run", config, "全流程处理语音、文本和传感器时序").run()
            self.assertEqual(report["status"], "success")
            entry = json.loads((root / "run" / "export" / "accepted" / "manifest.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(entry["episode_id"], "episode_audio_sensor_001")
            self.assertEqual(entry["robot_id"], "robot_demo")
            self.assertEqual({asset["modality"] for asset in entry["modalities"]}, {"audio", "text", "sensor"})
            self.assertTrue(all(len(asset["lineage"]["source_sha256"]) == 64 for asset in entry["modalities"]))
            sensor = next(asset for asset in entry["modalities"] if asset["modality"] == "sensor")
            self.assertEqual(sensor["metadata"]["fields"], ["joint_1", "joint_2"])
            self.assertTrue(sensor["qc"]["passed"])
            samples = [
                json.loads(line)
                for line in (root / "run" / "export" / "accepted" / "aligned_samples.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(samples), 21)
            midpoint = next(sample for sample in samples if sample["timestamp_ns"] == 50_000_000)
            np.testing.assert_allclose(midpoint["modalities"]["sensor"][0]["values"], [0.05, 0.1])
            self.assertTrue(midpoint["modalities"]["sensor"][0]["interpolated"])
            self.assertEqual(set(midpoint["modalities"]), {"audio", "text", "sensor"})

    def test_alignment_required_modality_quarantines_record(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_audio_sensor_episode(root / "input")
            config = apply_overrides(
                load_config(),
                ["pipeline.max_quality_failure_rate=1.0", 'alignment.required_modalities=["image"]'],
            )
            report = Pipeline(root / "input", root / "run", config, "全流程处理语音、文本和传感器时序").run()
            self.assertEqual(report["status"], "success")
            self.assertEqual(report["summary"]["accepted_records"], 0)
            entry = json.loads((root / "run" / "export" / "quarantine" / "manifest.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(entry["alignment"]["status"], "alignment_quality_failed")
            self.assertEqual(entry["alignment"]["required_modalities"], ["image"])

    def test_preflight_checks_only_modalities_present_in_input(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_episode(root / "input")
            config = apply_overrides(
                load_config(),
                [
                    "operators.clean.video=not_installed",
                    "parameters.image.min_sharpness=1",
                    "pipeline.max_quality_failure_rate=1.0",
                ],
            )
            report = Pipeline(root / "input", root / "run", config).run()
            self.assertEqual(report["status"], "success")

    def test_manifest_rejects_asset_outside_input_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            input_dir = root / "input"
            input_dir.mkdir()
            (input_dir / "manifest.jsonl").write_text(
                json.dumps({"record_id": "bad", "modalities": {"text": ["../outside.txt"]}}) + "\n",
                encoding="utf-8",
            )
            report = Pipeline(input_dir, root / "run", load_config(), "清洗文本").run()
            self.assertEqual(report["status"], "failed")
            self.assertIn("路径越出输入目录", report["anomalies"][0]["error"])


if __name__ == "__main__":
    unittest.main()
