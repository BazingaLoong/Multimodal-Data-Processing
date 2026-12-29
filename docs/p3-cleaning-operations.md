# P3 数据清洗运行手册

`embodied_clean` 是独立于现有 `embodied_pipeline` 的清洗程序。它只执行结构校验、确定性修复、去重、隔离和人工复核，不执行图像标准化、音频重采样、语义标注或跨模态对齐。

## 环境检查

```bash
python3 -m pip install -e '.[test]'
ffmpeg -version
ffprobe -version
python3 -m embodied_clean validate-config --config configs/p3-clean.json
```

## 输入

目录扫描要求：`episode_*/image`、`episode_*/audio`、`episode_*/text`、`episode_*/sensor_series`。传感器资产必须通过 manifest 的 `metadata.profile_id` 明确选择 profile，因此生产运行推荐使用 `input_manifest.jsonl`：

```json
{"asset_id":"ep001_image_front","episode_id":"ep001","modality":"image","source_uri":"episode_001/image/front.png"}
{"asset_id":"ep001_audio_instruction","episode_id":"ep001","modality":"audio","source_uri":"episode_001/audio/instruction.wav","timestamp_start_ns":0}
{"asset_id":"ep001_text_instruction","episode_id":"ep001","modality":"text","source_uri":"episode_001/text/instruction.txt"}
{"asset_id":"ep001_sensor_joints","episode_id":"ep001","modality":"sensor_series","source_uri":"episode_001/sensor_series/joints.csv","metadata":{"profile_id":"joint_v1","units":{"timestamp_ns":"ns","joint_position":"rad","joint_velocity":"rad/s","joint_effort":"Nm"}}}
```

## 执行

```bash
python3 -m embodied_clean inspect \
  --config configs/p3-clean.json \
  --input /data/raw \
  --manifest /data/raw/input_manifest.jsonl

python3 -m embodied_clean run \
  --config configs/p3-clean.json \
  --input /data/raw \
  --manifest /data/raw/input_manifest.jsonl \
  --output /data/runs/p3-run-001

python3 -m embodied_clean verify-run --run /data/runs/p3-run-001
```

批次门控触发时退出码为 `2`，不会发布 `clean/`。人工检查报告后可以从 checkpoint 发布：

```bash
python3 -m embodied_clean resume \
  --config configs/p3-clean.json \
  --input /data/raw \
  --manifest /data/raw/input_manifest.jsonl \
  --output /data/runs/p3-run-001 \
  --approve-critical
```

退出码：`0` 成功，`1` 配置/环境错误，`2` 等待确认，`3` 完整性验证失败。

## 输出与恢复

- `input_snapshot.jsonl`：确定性输入快照。
- `plan.json`：算子、配置哈希和输出计划。
- `state/checkpoint.json`：中断恢复和 task cache hit 依据。
- `clean/accepted|quarantine|review/manifest.jsonl`：互斥的最终资产状态。
- `clean/episode_manifest.jsonl`：episode 完整性与必需模态状态。
- `reports/cleaning_report.json|md`：问题码、重复组和批次门控结果。
- `clean/COMPLETE`：原子发布完成标记；缺失时下游不得消费该 run。

原始目录只读使用。程序不会移动、覆盖或删除源资产；`verify-run` 会同时验证源校验和、accepted 派生资产校验和和 episode 计数。
