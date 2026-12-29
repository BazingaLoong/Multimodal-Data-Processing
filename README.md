# 具身智能多模态数据处理 Agent

本项目是一个完全本地运行的配置驱动流水线 Agent，面向单机 CPU/GPU 环境。它根据自然语言提示词选择处理阶段和模态，完成数据发现、清洗、质检、轨迹后处理、自动标注、时间对齐、标准化导出与报告生成，不调用云端模型或数据服务。

当前内置算子覆盖七类模态：图像、视频、音频、点云、文本、通用传感器时序、关节/末端轨迹。实际业务至少要提供两类；示例和测试覆盖图像、音频、文本、点云、传感器时序和轨迹。

## P3 独立数据清洗

项目同时提供严格遵循 P3 清洗边界的 `embodied_clean` 包。该入口只处理图像、音频、文本和 `sensor_series` 的结构缺陷、确定性修复、去重与路由，不执行旧流水线 clean 阶段中的 RGB 转换、音频重采样，也不执行质检、标注或对齐。

```bash
python3 -m embodied_clean run \
  --config configs/p3-clean.json \
  --input /data/raw \
  --manifest /data/raw/input_manifest.jsonl \
  --output /data/runs/p3-run-001

python3 -m embodied_clean verify-run --run /data/runs/p3-run-001
```

完整输入契约、人工确认与恢复流程见 [P3 数据清洗运行手册](docs/p3-cleaning-operations.md)。

## 快速运行

环境要求：Python 3.10+、NumPy、Pillow；视频处理另需本机 `ffprobe`。

```bash
python3 examples/create_demo.py --output /tmp/embodied_demo

python3 -m embodied_pipeline \
  --input /tmp/embodied_demo \
  --prompt "清洗、质检、自动标注图像、音频、文本、点云、传感器和轨迹，并标准化导出" \
  --config configs/local-cpu.json \
  --output runs/demo
```

只查看意图到算子的执行计划，不写数据：

```bash
python3 -m embodied_pipeline \
  --input /tmp/embodied_demo \
  --prompt "质检图像，跳过视频" \
  --set parameters.image.min_sharpness=12 \
  --dry-run
```

运行测试：

```bash
python3 -m unittest discover -s tests -v
```

## ROS2 MCAP 数据有效性检测

按 MCAP 物理记录顺序执行 chunk/data-section CRC 校验、逐 topic 时间戳回退、有效时长、丢帧和 topic 完整性检测：

```bash
mcap-validator rosbag_0.mcap \
  --timestamp-source log_time \
  --min-duration-sec 30 \
  --max-gap-sec 1 \
  --expected-topic /camera/image_raw \
  --expected-topic /joint_states \
  --expected-rate /camera/image_raw=30 \
  --expected-rate /joint_states=100 \
  --max-frame-loss-ratio 0.01 \
  --strict-topics \
  --output mcap_report.json
```

返回码：`0` 表示有效，`2` 表示完成检测但未通过，`1` 表示文件或参数错误。`--topic /camera/image_raw` 可重复传入，用于限定关键 topic；指定但缺失的 topic 会使检测失败。

默认检测 MCAP `log_time`；可切换为 `publish_time`。这里不解析 ROS 消息载荷中的 `header.stamp`。文件级有效时长取各 topic 有效时长最大值，避免多 topic 重叠计时；显式指定的关键 topic 则必须分别满足最少消息数和最小时长。

- **CRC**：校验 MCAP chunk CRC 和 DataEnd 数据段 CRC。文件没有写入可用 CRC 时默认不通过；可用 `--allow-missing-crc` 改为仅报告。摘要区 CRC 不计入消息数据保护范围。
- **丢帧**：优先使用有效的 MCAP channel sequence；sequence 恒定时，使用 `--expected-rate TOPIC=HZ` 配置的期望周期估算。`--frame-gap-tolerance-ratio` 用于吸收采样抖动。
- **topic 完整性**：`--expected-topic` 检查缺失和空 topic；增加 `--strict-topics` 后，期望集合之外的 topic 也会导致失败。

算法按算子独立拆分，`mcap_validation.py` 只负责单次流式扫描编排和 CLI：

```text
embodied_pipeline/algorithms/
  timestamp_rollback.py   # 时间戳回退分类
  effective_duration.py   # 有效时长与连续片段
  crc_validation.py       # Chunk/DataEnd CRC 校验
  frame_loss.py           # sequence/期望频率丢帧检测
  topic_integrity.py      # 缺失、空和非预期 topic 检测
```

全部 16 个已开发算子的输入契约、执行逻辑、关键参数、输出语义、降级行为和标定
建议见 [具身智能数据算子参考手册](docs/operator-reference.md)。

## 输入组织

推荐按 episode 建目录。没有 `manifest.jsonl` 时，Agent 默认将同一父目录中的不同模态文件组合成一条多模态记录：

```text
raw/
  episode_001/
    image.png
    command.wav
    instruction.txt
    pointcloud.xyz
    state.sensor.json
    trajectory.traj.json
  episode_002/
    ...
```

文件名后缀映射可在 `discovery.extensions` 中修改。音频支持 WAV、FLAC；传感器时序支持 `.sensor.json/.csv/.npy/.npz`；轨迹支持 `.traj.json`、`.trajectory.json`、CSV 和 NPY；点云支持 XYZ、ASCII PCD、ASCII PLY。二进制 PCD/PLY 应先离线转换为受支持格式。

也可以提供 `raw/manifest.jsonl`，每行一条记录。单值或数组都可以表示同类多个资产：

```json
{"record_id":"episode_001","robot_id":"arm_01","embodiment_type":"6dof_arm","task_instruction":"拿起红色方块","start_time_ns":0,"timebase":"monotonic_ns","modalities":{"image":[{"path":"episode_001/rgb.png","timestamp_start_ns":0}],"audio":["episode_001/command.wav"],"sensor":["episode_001/state.sensor.json"],"text":["episode_001/instruction.txt"],"trajectory":["episode_001/motion.traj.json"]}}
```

Manifest 中的资产既可以是路径字符串，也可以是包含 `path`、`timestamp_start_ns`、`timestamp_end_ns` 等字段的对象。资产路径必须位于输入目录内。

对齐阶段把资产时间戳视为 episode 相对时间，并统一加上记录级 `start_time_ns`。如果资产时间戳已经是绝对时间，输入侧应将 `start_time_ns` 设为 0 或先转换为 episode 相对时间，避免重复偏移。缺失时间戳不会被猜测或补造。

轨迹 JSON 的标准输入为：

```json
{
  "timestamps": [0.0, 0.1, 0.2],
  "samples": [[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.2, 0.0, 1.0]],
  "units": {"time": "s", "position": "m"}
}
```

## 流程与数据传递

| 环节 | 输入 | 输出/内部传递 | 失败处理 |
|---|---|---|---|
| ingest | 输入目录或 manifest | 统一 record：`record_id`、`source`、`assets[]` | 目录/格式错误终止本环节；无匹配数据终止 |
| clean | 原始资产 | `work/clean/<asset_id>/` 标准资产；资产携带 `clean_path`、`metadata` | 按 `retry_count` 重试；仍失败则 `quarantine` 或 `drop` |
| quality | 标准资产及 metadata | 资产增加 `qc.passed/checks/metrics/failures` | 单项不通过进入隔离；整体失败率超阈值时暂停并请求确认 |
| postprocess | 通过质检且显式声明动作列的轨迹 | 动作突变报告、无效片段掩码、分段 EMA、后置复检及派生轨迹 | 不猜测动作列；无动作映射时显式跳过，检查失败时记录进入隔离 |
| annotate | 已通过质检的资产 | 资产增加 `annotation.model/labels/summary/attributes` | 重试；仍失败时该记录进入隔离 |
| align | 已通过质检的时间戳资产 | 统一纳秒时间轴及 `AlignedSample`；传感器/轨迹线性插值并保留插值掩码 | 禁止外推；缺少必需模态的样本丢弃，无有效样本的记录进入隔离 |
| export | 所有 record 与资产状态 | JSONL manifest、资产目录、schema、dataset 元数据 | 原子生成本次 export；不覆盖非空运行目录 |

标准化资产格式：

| 模态 | clean 后格式 | 自动质检指标示例 |
|---|---|---|
| 图像 | RGB PNG | 宽高、梯度清晰度、对比度、熵、暗/过曝比例、dHash 重复检测 |
| 视频 | 原容器复制，元数据标准化 | 时长、FPS、宽高、有效视频流 |
| 音频 | 16 kHz 单声道 PCM16 WAV | 时长、采样率、削波率、静音比例 |
| 点云 | NPZ 的 `points: float32[N,D]` | 点数、有限值比例、空间范围 |
| 文本 | UTF-8 规范化 TXT | 字符数、词元数、唯一率、替换字符率 |
| 传感器 | NPZ 的 `timestamps_ns + values` | 点数、有限值比例、时间单调性、重复时间戳、采样抖动 |
| 轨迹 | JSON 的 `samples + timestamps` | 点数、时间单调性、时长、最大步长/速度 |

各阶段只向下一阶段传递统一的 record/asset 结构，不直接隐式共享可变全局数据。每个清洗产物携带源文件 SHA-256、派生文件 SHA-256、算子和参数血缘；异常统一写入 `logs/events.jsonl`，最终状态写入 `reports/pipeline_report.json`。

## 提示词到任务映射

| 意图 | 识别词示例 | 结果 |
|---|---|---|
| clean | 清洗、clean | 选择清洗阶段 |
| quality | 质检、质量检查、QC、validate | 选择质检阶段 |
| postprocess | 后处理、预处理、动作平滑、无效片段裁剪 | 选择轨迹后处理阶段，并自动前置 clean、quality |
| annotate | 标注、打标、label、annotate | 选择标注阶段 |
| align | 对齐、时间同步、alignment、synchronize | 选择多模态时间对齐阶段 |
| export | 导出、标准化、normalize、export | 选择导出阶段 |
| 全流程 | 全流程、完整流程、流水线、end-to-end | clean、quality、postprocess、annotate、align、export 全部执行 |

提示词同时识别图像、视频、点云、文本、轨迹等模态词，并据此过滤输入。没有识别出阶段词时默认执行全流程；未指定模态时处理全部已发现模态。`不质检`、`跳过视频` 等简单否定词也会被识别。

显式配置 `pipeline.stages` 的优先级高于提示词阶段选择。`quality`、`postprocess`、`annotate`、`export` 会自动前置 `clean`；`postprocess` 与 `align` 会自动前置 `quality`。复杂参数不依赖自然语言猜测，统一使用 `--set key=value` 或 JSON 配置覆盖。

## 配置参数

内置默认值位于 `embodied_pipeline/defaults.json`，用户配置与默认值深度合并。配置只写需要覆盖的字段即可。

| 参数 | 默认值 | 可调范围/说明 |
|---|---:|---|
| `pipeline.retry_count` | 1 | >=0 的整数；每资产失败后的额外重试次数 |
| `pipeline.on_error` | `quarantine` | `quarantine` 保留失败样本；`drop` 丢弃并从 accepted/quarantine 资产导出中排除 |
| `pipeline.max_quality_failure_rate` | 0.35 | 0.0–1.0；严格大于阈值时暂停 |
| `parameters.image.min_width/min_height` | 32/32 | >=1 像素 |
| `parameters.image.max_width/max_height` | 16384 | >=对应 minimum |
| `parameters.image.min_sharpness` | 8.0 | >=0；水平/垂直灰度梯度平方均值之和，需按相机调整 |
| `parameters.image.min_contrast` | 5.0 | >=0；灰度标准差 |
| `parameters.image.max_dark_ratio` | 0.98 | 0.0–1.0；灰度值低于 10 的像素比例上限 |
| `parameters.image.duplicate_hamming_distance` | 0 | >=0；dHash 汉明距离，越大查重越激进 |
| `parameters.video.min_duration_sec` | 0.1 | >0 秒 |
| `parameters.video.min_width/min_height` | 32/32 | >=1 像素 |
| `parameters.audio.target_sample_rate` | 16000 | 标准化采样率；当前输出 PCM16 单声道 WAV |
| `parameters.audio.max_clipping_ratio/max_silence_ratio` | 0.01/0.95 | 0.0–1.0 |
| `parameters.pointcloud.min_points` | 10 | >=1 |
| `parameters.pointcloud.min_finite_ratio` | 0.99 | 0.0–1.0 |
| `parameters.pointcloud.min_extent_m/max_extent_m` | 0.0001/1000 | 米；按传感器量程调整 |
| `parameters.text.min_chars/max_chars` | 2/1000000 | >=0；max >= min |
| `parameters.text.min_unique_token_ratio` | 0.03 | 0.0–1.0 |
| `parameters.text.max_replacement_char_ratio` | 0.01 | 0.0–1.0 |
| `parameters.sensor.min_samples` | 2 | >=0；通用时序最少样本数 |
| `parameters.sensor.max_nonfinite_ratio` | 0.01 | 0.0–1.0 |
| `parameters.sensor.max_interval_jitter_ms` | 50.0 | 允许的采样间隔标准差，单位毫秒 |
| `parameters.trajectory.min_points` | 2 | >=2 |
| `parameters.trajectory.min_duration_sec` | 0.001 | >0 秒 |
| `parameters.trajectory.max_step_m` | 10.0 | >0 米；用于发现编码错位、单位错误或跳变 |
| `postprocessing.trajectory.action_indices` | `[]` | 原轨迹 `samples` 中的动作列；必须显式配置，空数组会审计为跳过 |
| `postprocessing.trajectory.step_limits` | `null` | 动作步长限制，支持正标量或逐动作维度数组；`null` 表示不据此裁剪 |
| `postprocessing.trajectory.smoothing_alpha` | 0.3 | `(0,1]`；分段因果 EMA，越接近 1 平滑越弱 |
| `postprocessing.trajectory.padding_before_ms/after_ms` | 200/200 | 二级及以上异常区间的前后保护边界 |
| `postprocessing.trajectory.min_valid_duration_sec` | 0.5 | 裁剪后有效连续片段最短时长 |
| `annotation.command_timeout_sec` | 60 | >0 秒 |
| `alignment.target_hz` | 10.0 | >0 Hz；生成统一策略时间轴 |
| `alignment.max_time_delta_ms` | 50.0 | >=0 ms；插值或离散资产匹配允许的最大源时间偏差 |
| `alignment.max_hold_ms` | 200.0 | >=0 ms；无结束时间的低频状态最大保持时间 |
| `alignment.required_modalities` | `[]` | 每个有效对齐样本必须包含的模态；不满足时样本丢弃 |
| `export.format` | `jsonl` | 当前实现为 `jsonl` |
| `export.copy_assets` | `true` | true 复制资产；false 在 manifest 写绝对路径 |

算子通过配置选择，例如：

```bash
python3 -m embodied_pipeline ... \
  --set operators.quality.image=image_quality_v1 \
  --set operators.annotate.trajectory=rule_v1 \
  --set parameters.image.min_sharpness=12
```

内置清洗算子是 `image_v1`、`video_probe_v1`、`audio_pcm_v1`、`pointcloud_array_v1`、`text_utf8_v1`、`sensor_array_v1`、`trajectory_array_v1`；内置质检算子是各模态的 `*_quality_v1`，其中图像质检已接入内容可用性检测；轨迹后处理算子是 `trajectory_postprocess_v1`；内置自动标注模型是 `rule_v1`。

轨迹后处理示例（`continuous_indices` 和 `discrete_indices` 是动作子矩阵内的索引）：

```bash
python3 -m embodied_pipeline \
  --input /data/trajectory \
  --output runs/trajectory-postprocess \
  --prompt "后处理轨迹并导出" \
  --set postprocessing.trajectory.action_indices='[1,2,3,4,5,6,7]' \
  --set postprocessing.trajectory.continuous_indices='[0,1,2,3,4,5]' \
  --set postprocessing.trajectory.discrete_indices='[6]' \
  --set postprocessing.trajectory.step_limits='[0.5,0.5,0.5,0.5,0.5,0.5,1.0]'
```

## 本地模型标注

将某个模态的标注算子设为 `command_v1`，并提供本地命令数组。Agent 通过 stdin 传入 JSON，从 stdout 接收 JSON：

```json
{
  "operators": {"annotate": {"image": "command_v1"}},
  "annotation": {"commands": {"image": ["python3", "examples/local_annotator.py"]}}
}
```

模型输出必须为对象，建议包含：

```json
{"labels":["pick","red_block"],"summary":"...","attributes":{"confidence":0.93}}
```

完整示例见 `configs/local-model-command.json`。命令在本机子进程运行，可使用已配置好的 GPU 推理脚本；项目本身不包含也不会下载任何模型权重。

## 人工确认与失败策略

以下关键点不会被 Agent 静默跨越：

1. 质检不通过率严格大于 `max_quality_failure_rate` 时，在标注和导出前停止。
2. 所选阶段/模态需要的算子不存在、未配置自定义命令，或视频处理缺少 `ffprobe` 时，在执行前停止。

CLI 返回码为 `2`，`pipeline_report.json` 中 `status=needs_confirmation` 并给出原因与覆盖方式。人工检查后，可重新执行并增加 `--approve-critical`。此时缺失算子覆盖下无法处理的资产会按 `on_error` 进入隔离，质检超阈值也会继续下游。

`on_error=drop` 会记录异常并丢弃失败资产；`quarantine` 会保留原始来源、错误与可用元数据，便于回流修复。导出报告始终保留异常记录。

## 输出与反馈

每次运行目录结构：

```text
runs/<run_id>/
  work/clean/                         # 阶段交接资产
  work/postprocess/                   # 裁剪、平滑后的派生轨迹
  export/
    manifest.jsonl                    # 全部记录
    aligned_samples.jsonl             # 全部统一时间轴样本
    accepted/manifest.jsonl           # 通过质检并完成标注
    accepted/aligned_samples.jsonl    # accepted 记录的对齐样本
    quarantine/manifest.jsonl         # 异常、质检或标注失败记录
    accepted/assets/...
    quarantine/assets/...
    schema.json
    dataset.json
  logs/events.jsonl                   # 带时间戳的阶段、资产异常事件
  reports/pipeline_report.json        # 机器可读完整报告
  reports/pipeline_report.md          # 人工审阅报告
```

报告包含输入/输出资产量、accepted/quarantine 记录数、各环节耗时、质检通过率、异常列表、确认原因、导出路径。每个环节结束都会刷新报告，因此中途暂停或失败时仍有可追踪结果。

## 适用边界与安全

- 规则标注适合构建可运行基线、质量标签与数据管理索引，不等同于语义目标检测。生产级语义标注应接入团队在本机部署并验证过的模型命令。
- 视频当前复制原容器，不做转码或逐帧质量分析；点云仅支持 ASCII PCD/PLY 和 XYZ。需要大规模高性能处理时，应增加对应流式解码算子。
- `max_step_m`、轨迹单位和时间单调性是数据质量检查，不替代机器人坐标标定、碰撞检查、速度/力矩限制和急停验证。轨迹数据用于训练或真机部署前必须核对坐标系、时间基、传感器时延和硬件安全边界。
- 所有处理默认仅访问本机文件；提示词、图像和轨迹不会上传。接入自定义命令时，团队仍需审查该脚本的网络访问、模型许可、敏感信息读取和日志脱敏策略。
- 图像数据和轨迹可能包含人脸、场地、工位或操作行为信息，应按组织合规要求设置访问控制、保留周期和导出审批。
