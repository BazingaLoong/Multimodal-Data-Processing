#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import wave
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 P3 四模态清洗演示数据")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.output)
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"输出目录非空: {root}")
    episode = root / "episode_001"
    for modality in ("image", "audio", "text", "sensor_series"):
        (episode / modality).mkdir(parents=True, exist_ok=True)

    pixels = (np.indices((64, 96)).sum(axis=0) % 255).astype(np.uint8)
    Image.fromarray(pixels).save(episode / "image" / "front.png")
    (episode / "text" / "instruction.txt").write_text("抓取红色方块", encoding="utf-8")

    sample_rate = 16000
    timeline = np.arange(sample_rate, dtype=np.float32) / sample_rate
    samples = (np.sin(2 * np.pi * 440 * timeline) * 0.2 * 32767).astype("<i2")
    with wave.open(str(episode / "audio" / "instruction.wav"), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.tobytes())

    with (episode / "sensor_series" / "joints.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp_ns", "joint_position", "joint_velocity", "joint_effort"])
        for index in range(5):
            writer.writerow([index * 20_000_000, index * 0.1, index * 0.2, index * 0.3])

    metadata = {
        "profile_id": "joint_v1",
        "clock_domain": "ptp",
        "robot_id": "demo_arm",
        "calibration_version": "demo-v1",
        "units": {
            "timestamp_ns": "ns",
            "joint_position": "rad",
            "joint_velocity": "rad/s",
            "joint_effort": "Nm",
        },
    }
    rows = [
        {"asset_id": "demo_image_front", "episode_id": "episode_001", "modality": "image", "source_uri": "episode_001/image/front.png"},
        {"asset_id": "demo_audio_instruction", "episode_id": "episode_001", "modality": "audio", "source_uri": "episode_001/audio/instruction.wav", "timestamp_start_ns": 0},
        {"asset_id": "demo_text_instruction", "episode_id": "episode_001", "modality": "text", "source_uri": "episode_001/text/instruction.txt"},
        {"asset_id": "demo_sensor_joints", "episode_id": "episode_001", "modality": "sensor_series", "source_uri": "episode_001/sensor_series/joints.csv", "metadata": metadata},
    ]
    (root / "input_manifest.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(root.resolve())


if __name__ == "__main__":
    main()
