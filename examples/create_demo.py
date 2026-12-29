#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np
from PIL import Image


def create_episode(root: Path, index: int) -> None:
    rng = np.random.default_rng(index)
    episode = root / f"episode_{index:03d}"
    episode.mkdir(parents=True, exist_ok=False)

    gradient = np.linspace(40, 215, 256, dtype=np.float32)
    grid = np.tile(gradient, (192, 1))
    if index % 2 == 0:
        yy, xx = np.indices(grid.shape)
        grid = np.where(((xx // 24) + (yy // 24)) % 2 == 0, 30, 230).astype(np.float32)
    noise = rng.normal(0, 24, size=(192, 256))
    image = np.clip(grid + noise, 0, 255).astype(np.uint8)
    Image.fromarray(image, mode="L").convert("RGB").save(episode / "image.png")

    (episode / "instruction.txt").write_text(
        f"拿起第 {index} 个红色方块并移动到桌面右侧。"
        "Move the red block to the right side of the table.",
        encoding="utf-8",
    )

    sample_rate = 16000
    audio_time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    audio = (np.sin(2 * np.pi * (380 + index * 20) * audio_time) * 0.2 * 32767).astype("<i2")
    with wave.open(str(episode / "command.wav"), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(audio.tobytes())

    timestamps = np.arange(0, 1.01, 0.1)
    samples = np.column_stack(
        [
            timestamps,
            np.sin(timestamps * np.pi),
            np.cos(timestamps * np.pi) + index * 0.1,
        ]
    )
    (episode / "trajectory.traj.json").write_text(
        json.dumps({"timestamps": timestamps.tolist(), "samples": samples.tolist(), "units": {"time": "s", "position": "m"}}),
        encoding="utf-8",
    )

    (episode / "state.sensor.json").write_text(
        json.dumps(
            {
                "timestamps_ns": (timestamps * 1e9).astype(np.int64).tolist(),
                "values": samples[:, 1:].tolist(),
                "fields": ["joint_1", "joint_2"],
                "units": ["rad", "rad"],
            }
        ),
        encoding="utf-8",
    )

    points = rng.normal(size=(200, 3)).astype(np.float32) * [0.4, 0.2, 0.1]
    np.savetxt(episode / "pointcloud.xyz", points, fmt="%.6f")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成具身智能多模态演示数据")
    parser.add_argument("--output", default="examples/demo_data")
    args = parser.parse_args()
    root = Path(args.output)
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"输出目录非空: {root}")
    root.mkdir(parents=True, exist_ok=True)
    for index in (1, 2):
        create_episode(root, index)
    print(root.resolve())


if __name__ == "__main__":
    main()
