# 具身智能多模态数据处理 Agent 开发方案规划

> 执行状态（2026-10-27）：当前可运行基线已覆盖 P0–P2 的核心链路；数据处理 Agent 已增加轨迹 `postprocess` 阶段，编排动作突变检测、无效片段裁剪、分段 EMA、后置复检和血缘导出，图像质检已接入内容可用性算子。P3 已完成统一纳秒时间轴、传感器/轨迹无外推线性插值、离散模态时间门控、必需模态隔离和 `AlignedSample` JSONL 导出。空间 TF2 对齐、时钟漂移估计以及音视频 P95 基准评测尚未实现，因此 P3 当前为“时间对齐基线完成，完整验收未通过”。

## 文档信息

| 项目 | 内容 |
|---|---|
| 文档类型 | 系统开发与实施规划 |
| 适用领域 | 具身智能、多模态数据工程、VLA、机器人 Agent |
| 部署原则 | 本地优先，CPU/GPU 单机可运行 |
| 覆盖模态 | 图像、语音、文本、传感器时序数据 |
| 建议周期 | 20–24 周 |
| 版本 | 1.0 |

## 总体定位

建设一个**本地优先、配置驱动、可审计、可持续迭代**的具身智能数据平台与 Agent 系统：

- 覆盖图像、语音、文本、传感器时序数据四类核心模态。
- 自动完成接入、清洗、质检、标注、时间对齐、多模态融合、标准化导出和数据回流。
- 为模仿学习、强化学习、VLA 与世界模型训练提供统一数据接口。
- 数据 Agent 与机器人控制 Agent 解耦；数据 Agent 不进入实时安全控制链路。
- 第一阶段以离线或准实时处理为主，不承诺硬实时；机器人底层控制继续由本地控制器执行。

---

## (a) 项目目标与范围界定

### 1. 项目目标

| 目标 | 建议验收标准 |
|---|---|
| 四类模态接入 | 图像、语音、文本、传感器时序数据能够独立及组合入库 |
| 数据全生命周期自动化 | 接入、清洗、质检、标注、对齐、导出和报告全流程可配置执行 |
| 多模态一致性 | 音视频时间偏移 P95 ≤ 50 ms；IMU、关节、图像对齐误差可配置且可追踪 |
| 最小化人工干预 | 只有质检失败率超阈值、标签冲突、算子缺失或安全风险时暂停 |
| 数据可复现 | 相同输入、配置、模型版本和随机种子可生成等价数据集 |
| 数据可追溯 | 所有产物记录来源、算子版本、参数、模型版本、校验和与血缘关系 |
| 本地化部署 | 推理、标注、处理、评测均可在本机 CPU/GPU 完成，不依赖云服务 |
| 闭环能力 | 机器人执行失败、人工纠错和低置信样本可自动回流到待处理数据池 |

### 2. 第一阶段范围

**包含：**

- 单机器人或少量机器人平台的数据接入。
- 1–7 路相机、麦克风阵列、关节编码器、IMU、力/力矩和触觉传感器。
- 指令文本、人工语音、ASR 转写文本。
- 表取放、开关门、按钮操作、短程导航等结构化任务。
- 单机数据管线、单机 GPU 推理和仿真评测。
- 数据集导出为可直接供 PyTorch、LeRobot 类训练流程读取的格式。

**暂不包含：**

- 从零预训练 VLA 或世界模型。
- 大规模多机器人分布式训练调度。
- 安全认证级实时控制系统。
- 云端多租户服务和公网数据共享。
- 任意非结构化场景下的全自主长期任务。

### 3. 前置假设

- 机器人具备 ROS 2 接口或可导出统一的关节、图像和传感器消息。
- 各传感器至少能够提供采集时间戳；高精度同步优先采用硬件触发或 PTP。
- 第一阶段以离线处理为主，数据 Agent 决策延迟目标为 P95 < 3 秒。
- 生产环境训练策略以经过筛选的高质量 episode 为单位，而不是单帧或孤立样本。

### 4. 关键决策点

| 决策 | 建议 | 原因 |
|---|---|---|
| Agent 是否直接控制电机 | 否 | 数据 Agent 的延迟和不确定性不适合进入安全控制链路 |
| episode 是否作为一等数据对象 | 是 | 具身任务依赖连续时序、动作和结果，单帧无法表达闭环 |
| 原始数据是否覆盖 | 否 | 原始数据不可变，所有清洗产物作为派生版本保存 |
| 云端是否作为必需组件 | 否 | 满足隐私、离线运行和本地部署要求 |
| 首阶段是否训练大模型 | 否 | 先建设高质量数据与评测闭环，再选择 VLA 基座 |

---

## (b) 系统架构设计

### 1. 模块划分

| 模块 | 主要职责 | 关键输出 |
|---|---|---|
| 任务接口层 | 接收提示词、配置、数据集选择和人工审批 | 结构化任务计划 |
| Agent 编排层 | 意图解析、算子匹配、阶段调度、失败恢复 | 可审计执行图 |
| 模态接入层 | 相机、麦克风、文本、ROS/CSV/Parquet 传感器适配 | `RawAsset` |
| 时间与空间同步层 | 硬件时钟、PTP、TF、外参、传感器时间戳标准化 | `SynchronizedEpisode` |
| 数据湖与元数据目录 | 原始资产、派生资产、标签、血缘和版本管理 | Manifest、Catalog |
| 清洗与质检层 | 解码验证、去重、缺失检测、指标计算和质量门控 | `QCResult` |
| 自动标注层 | 规则、本地视觉模型、ASR、VLM、事件检测 | `Annotation` |
| 融合与对齐层 | 时间窗对齐、空间坐标统一、语义片段匹配 | `AlignedSample` |
| 数据集导出层 | JSONL、Parquet、NPZ、视频及 schema 导出 | 可训练数据集 |
| 训练与评测层 | 模仿学习、强化学习、VLA 微调、仿真评测 | 模型、指标和失败样本 |
| 运行时 Agent | 感知、决策、技能执行、监控、恢复 | 动作块和任务轨迹 |
| 安全与治理层 | 安全包络、隐私脱敏、审计、访问控制 | 安全告警和审计记录 |
| 可观测性平台 | 日志、指标、异常事件、人工确认和报告 | JSON/Markdown 报告 |

### 2. 系统架构原则

1. **数据面与控制面分离**：数据管线通过任务队列运行，机器人控制通过独立进程运行。
2. **原始数据不可变**：所有清洗、标注、融合结果均为版本化派生资产。
3. **统一数据契约**：不同模态通过统一 episode、sample 和 annotation schema 交互。
4. **插件式算子**：清洗、质检、标注模型和动作策略均通过注册表选择。
5. **安全门独立**：模型输出必须经过本地安全校验器后才能进入机器人执行。
6. **失败数据优先保留**：异常样本默认进入隔离区，不默认丢弃。
7. **本地模型可替换**：规则模型作为基线，VLA、ASR、VLM 均可通过接口替换。

### 3. 数据流图

```mermaid
flowchart TD
    A[图像/语音/文本/传感器时序] --> B[模态接入适配器]
    B --> C[原始数据湖\n不可变资产]
    B --> D[元数据目录\nEpisode/Asset/Lineage]

    C --> E[时间同步与坐标变换]
    D --> E
    E --> F[清洗与规范化]
    F --> G[自动质检]
    G -->|通过| H[自动/人工标注]
    G -->|失败| Q[隔离区与异常报告]

    H --> I[多模态融合与对齐]
    I --> J[标准化数据集导出]
    J --> K[训练与仿真/真机评测]
    K --> L[模型注册与策略发布]
    L --> M[运行时 Agent\n感知-决策-执行]
    M --> N[机器人平台]
    N --> O[新 Episode、失败与纠错数据]
    O --> C

    P[提示词/配置/人工审批] --> R[Agent 编排器]
    D --> R
    R --> F
    R --> G
    R --> H
    R --> J
    R --> S[结构化日志与报告]
    Q --> S
    K --> S
```

### 4. 两级 Agent 数据流

```text
数据处理 Agent：
提示词 → 意图解析 → 选择模态和阶段 → 算子校验
→ 执行清洗/质检/后处理/标注/对齐/导出 → 质量门控 → 报告

运行时具身 Agent：
多模态观测 → 状态估计 → 任务规划 → 安全校验
→ 动作块生成 → 机器人执行 → 结果监测 → 数据回流
```

### 5. 核心数据契约

```text
RawAsset
  asset_id
  episode_id
  modality
  source_uri
  timestamp_start_ns
  timestamp_end_ns
  checksum
  sensor_metadata

Episode
  episode_id
  robot_id
  embodiment_type
  task_instruction
  start_time_ns
  timebase
  assets[]

AlignedSample
  sample_id
  episode_id
  timestamp_ns
  images[]
  audio[]
  text_tokens[]
  sensor_state[]
  action
  alignment_quality

DatasetRecord
  record_id
  modalities[]
  annotations[]
  qc
  lineage
  split
  status
```

### 6. 编排器实现伪代码

```python
def process_task(prompt, config, data_scope):
    intent = parse_intent(prompt, config)
    required_stages = resolve_dependencies(intent.stages)
    operators = resolve_operators(
        modalities=intent.modalities,
        stages=required_stages,
        config=config
    )

    validate_operators(operators)
    validate_config_ranges(config)

    if operators.missing and not config.approve_critical:
        return request_human_confirmation(
            code="MISSING_OPERATOR",
            details=operators.missing
        )

    for stage in required_stages:
        result = run_stage_with_retry(
            stage=stage,
            operators=operators[stage],
            retry_count=config.pipeline.retry_count
        )
        append_structured_log(stage, result)

        if result.failure_rate > config.pipeline.max_qc_failure_rate:
            return save_checkpoint_and_request_confirmation(result)

    return export_dataset_and_report()
```

---

## (c) 多模态数据接入与预处理方案

> P3 清洗阶段的详细执行顺序、数据契约、配置、异常码、测试和开发任务，见 [P3 多模态数据清洗独立开发手册](./p3-data-cleaning-independent-development-manual.md)。

### 1. 统一算子接口

所有模态适配器遵循统一接口：

```python
def process_asset(asset, params, model_registry):
    validate_input(asset)
    cleaned = normalize(asset, params)
    qc = measure_quality(cleaned, params)
    annotation = annotate(cleaned, model_registry, params)
    return StageResult(
        asset=cleaned,
        qc=qc,
        annotation=annotation,
        lineage=build_lineage(asset, params)
    )
```

### 2. 图像数据处理

支持：JPEG、PNG、WebP、TIFF，以及从视频抽取的帧。

实现步骤：

1. 使用硬件解码或 Pillow/OpenCV 解码。
2. 校验分辨率、颜色空间、损坏块和 EXIF 方向。
3. 原始图像保持不可变，生成 RGB 规范化副本。
4. 计算尺寸、清晰度、对比度、亮度、饱和度和 dHash/pHash。
5. 按汉明距离检测重复帧和高度相似帧。
6. 可选使用 Grounding DINO 检测目标和 SAM 2 生成掩码。
7. 可选使用本地 Qwen-VL 类模型生成场景描述和动作相关标签。
8. 输出 `image.npz`、PNG 或训练所需压缩格式，以及 `annotation.json`。

建议质量参数：

| 指标 | 默认值 | 建议范围 |
|---|---:|---:|
| 最小分辨率 | 64×64 | 32–512 |
| 清晰度阈值 | 由相机标定确定 | `0.5×` 至 `2×` 基线 |
| 最大暗像素比例 | 0.95 | 0.5–1.0 |
| 重复汉明距离 | 2 bit | 0–8 |
| 最小颜色方差 | 5 | 1–30 |

失败处理：解码失败重试一次；仍失败则进入隔离区。重复帧不删除原图，在 manifest 中标记 `duplicate_of`。

### 3. 语音数据处理

支持：WAV、FLAC，以及视频中的音频轨。

实现步骤：

1. 使用 FFmpeg 抽取音频，原始采样率保持不变。
2. 生成标准化单声道派生版本，默认 16 kHz、16-bit PCM。
3. 使用 Silero VAD 删除或标记长静音段。
4. 使用 faster-whisper 进行本地 ASR，并保留词级时间戳。
5. 计算削波率、信噪比、静音比例、有效语音时长。
6. 可选使用本地说话人分离模型，但需先评估许可和数据合规。
7. 保存语音片段、完整转写、词级时间戳以及音频质量指标。

关键规则：

- 原始语音与 ASR 结果分开保存，避免转写错误破坏源数据。
- 低信噪比语音进入隔离区或标记为 `weak_label`。
- 涉及人员声音时默认执行访问控制，必要时进行声纹和敏感词脱敏。
- ASR 模型版本和语言配置必须进入 lineage。

### 4. 文本数据处理

支持：UTF-8/GB18030 文本、JSONL、ASR 转写、人工指令。

实现步骤：

1. 解码并执行 Unicode NFC 规范化。
2. 处理换行、控制字符和重复空白。
3. 进行语言识别、长度统计和乱码检测。
4. 使用规则或本地模型抽取动作、对象、空间关系和约束。
5. 将指令切分为高层子任务。
6. 将文本片段与对应动作时间段关联。
7. 可选进行 PII 脱敏和敏感指令标记。

标准输出：

```json
{
  "text": "把红色方块放到左侧托盘",
  "tokens": [],
  "intent": {
    "action": "pick_and_place",
    "object": "red_block",
    "target": "left_tray"
  },
  "time_span": [0.0, 4.2],
  "language": "zh"
}
```

失败处理：短于最小长度的文本隔离；编码异常优先重试 GB18030；语义冲突标记为待人工确认。

### 5. 传感器时序数据处理

覆盖：关节角、速度、力矩、IMU、触觉、夹爪开合、电池、底盘位姿。

推荐存储：

- 高频原始数据：Parquet 或按 episode 的压缩 NPZ。
- 元数据和索引：DuckDB/Parquet catalog。
- 小规模实时缓存：内存 ring buffer。

实现步骤：

1. 校验字段、单位、量纲、采样率和时间戳。
2. 检查 NaN、Inf、越界值、重复时间戳和时间倒序。
3. 对原始高频率数据不做默认插值，只生成派生对齐流。
4. 计算速度、加速度、jerk、力变化率和采样间隔抖动。
5. 使用阈值和变化点检测切分抓取、移动、接触、释放等动作阶段。
6. 标注异常事件，例如碰撞、力矩峰值、传感器丢帧和动作停滞。
7. 保存动作原值、单位、坐标系和机器人型号。

传感器质量规则：

| 检查 | 失败策略 |
|---|---|
| 时间戳不单调 | 隔离并保留原始文件 |
| 丢帧率超过阈值 | 降级为 `partial`，不进入首选训练集 |
| 单位或字段缺失 | 算子缺失，触发人工确认 |
| 关节值超出物理限制 | 隔离并进行硬件安全检查 |
| 高频数据仅少量缺口 | 可生成插值派生流，但保留缺口掩码 |

### 6. 模态失败策略汇总

| 失败类型 | 默认处理 |
|---|---|
| 单文件损坏 | 重试后隔离，不中断其他 episode |
| 编码或单位缺失 | 记录异常；无法修复时隔离 |
| 重复内容 | 保留原文件，标记重复关系 |
| 质检不通过 | 进入 quarantine，可人工恢复 |
| 标签置信度过低 | 降级为待复核，不直接进入训练集 |
| 单个模态缺失 | 允许生成不完整 episode，但按训练用途过滤 |
| 算子或模型缺失 | 执行前暂停，等待人工确认或替换算子 |
| 整体失败率超阈值 | 暂停标注和导出，输出确认请求 |

---

## (d) 数据融合与对齐机制

### 1. 时间对齐

统一使用纳秒整数时间戳，并保留：

- 传感器原始时间戳。
- 主机单调时钟时间。
- 统一 UTC 时间。
- 时钟源和同步误差估计。

对齐规则：

| 数据 | 对齐策略 |
|---|---|
| 图像与音频 | 最近邻，最大偏差可配置，默认 50 ms |
| 低频率文本 | 使用语义片段或语音词级时间戳建立区间 |
| 高频 IMU/关节 | 插值到目标策略时间轴，同时保存插值掩码 |
| 低频率任务状态 | 持有最近有效值，但限制最大保持时间 |
| 缺失时间戳 | 不默认推断；标记为 `time_sync_missing` |

禁止无界外推。超过最大允许时差的数据不得进入同一训练样本。

### 2. 空间对齐

- 使用 TF2/统一变换图管理 `world`、`base_link`、`camera_link`、`gripper_link` 等坐标系。
- 相机内参、外参和机器人关节链版本写入 episode metadata。
- 图像像素、点云和末端执行器位置必须能够映射到统一基座坐标系。
- 变换过期、时间戳无法匹配或标定版本不一致时，标记空间对齐失败。

### 3. 语义对齐

将任务指令、语音片段、视觉事件和动作阶段建立统一时间区间：

```text
指令：“拿起红色方块并放入左侧托盘”
  ↓ 语义切分
拿起阶段 [t0, t1] → 接近、抓取、抬升
移动阶段 [t1, t2] → 转向、接近托盘
放置阶段 [t2, t3] → 对齐、释放、撤回
```

语义对齐可通过规则、动作事件检测、VLM 或人工校正组合完成。低置信度片段应保留多个候选标签。

### 4. 融合层级

| 层级 | 方法 | 适用场景 |
|---|---|---|
| 原始级融合 | 时间同步后的图像、音频、传感器、动作联合存储 | 数据集构建 |
| 特征级融合 | 视觉 embedding、音频 embedding、状态向量拼接 | 感知模型和检索 |
| Token 级融合 | 图像 token、文本 token、状态 token 输入 VLA | VLA 训练与推理 |
| 决策级融合 | 各子模型输出置信度后融合 | 风险校验和多模型投票 |

### 5. 对齐伪代码

```python
def align_episode(episode, target_hz=30, max_time_delta_ms=50):
    timeline = build_target_timeline(episode, target_hz)
    result = []

    for timestamp in timeline:
        images = nearest_assets(
            episode.images,
            timestamp,
            max_delta=max_time_delta_ms
        )
        audio = overlapping_audio_window(
            episode.audio,
            timestamp,
            window_ms=200
        )
        text = active_text_span(episode.text, timestamp)

        sensors = interpolate_sensors(
            episode.sensor_streams,
            timestamp,
            extrapolate=False,
            retain_mask=True
        )

        state = transform_to_base_frame(
            images=images,
            sensors=sensors,
            tf=episode.tf_graph
        )

        if not validate_alignment(state):
            quarantine(episode, reason="alignment_quality_failed")
            continue

        result.append(AlignedSample(
            timestamp_ns=timestamp,
            images=images,
            audio=audio,
            text=text,
            sensors=state,
            alignment_quality=estimate_alignment_quality(state)
        ))

    return result
```

### 6. 对齐验收指标

- 音视频时间偏移 P95 ≤ 50 ms。
- 低频传感器最大保持时间不超过配置上限。
- 时间戳缺失率和插值比例可查询。
- 空间变换版本可以回溯到标定文件。
- 每条训练样本保留对齐质量分数，训练时可按分数过滤。

---

## (e) Agent 核心能力设计

### 1. 感知能力

感知模块负责把异构数据转为机器人状态：

- 图像编码和场景目标检测。
- 语音 VAD、ASR 和说话人信息。
- 文本意图与约束抽取。
- 关节、IMU、力/力矩和触觉状态估计。
- 多模态时间同步与空间坐标转换。
- 状态置信度、传感器健康度和异常标记。

输出统一的 `ObservationState`，而不是让决策模型直接读取零散原始文件。

### 2. 决策能力

采用分层决策：

| 层级 | 频率建议 | 责任 |
|---|---:|---|
| 高层任务规划 | 0.2–1 Hz | 任务拆分、技能选择、恢复策略 |
| VLA/策略决策 | 1–10 Hz | 根据指令和多模态状态生成动作块 |
| 本地安全控制 | 100–1000 Hz | 关节限制、速度限制、碰撞与急停 |

决策流程：

1. 规则引擎处理明确、安全的任务。
2. VLA 生成候选技能或动作块。
3. 世界模型或仿真器可选执行短时预测。
4. 风险评估器过滤不可行动作。
5. 低置信度或高风险动作触发人工确认或安全停止。
6. 执行结果写入 episode 和失败样本库。

### 3. 执行能力

执行层提供统一技能接口：

```text
navigate_to(target)
look_at(target)
reach(target_pose)
grasp(object_id, force_limit)
place(target_pose)
release()
home()
stop()
```

每个技能包含：

- 输入参数和前置条件。
- 最大执行时间和安全包络。
- 成功判定和失败类型。
- 可回滚动作。
- 所需传感器和最低数据质量。

### 4. 闭环控制伪代码

```python
async def agent_tick(instruction, observation):
    perception_state = perception.update(observation)

    if not perception_state.healthy:
        return safe_hold(reason="perception_degraded")

    plan = high_level_planner.plan(
        instruction=instruction,
        state=perception_state,
        memory=episodic_memory.latest()
    )

    candidate = policy_adapter.act(
        plan=plan,
        state=perception_state
    )

    validated = safety_supervisor.validate(
        candidate,
        joint_limits=robot.joint_limits,
        speed_limits=robot.speed_limits,
        workspace=robot.workspace,
        emergency_stop=robot.estop_state
    )

    if validated.status == "reject":
        return safe_hold(validated.reason)

    if validated.status == "needs_confirmation":
        return request_human_confirmation(validated.reason)

    result = robot.execute(validated.action_chunk)
    memory.append(observe_execution_result(result))

    if result.failed:
        recovery_plan = recovery_policy.propose(result.failure_type)
        return recovery_plan

    return result
```

### 5. 数据处理 Agent 能力

数据处理 Agent 负责：

- 解析“清洗图像、提取语音、对齐轨迹、导出训练集”等提示词。
- 映射到标准阶段和模态。
- 从算子注册表选择默认实现。
- 执行前检查依赖、模型和配置。
- 在质检失败率、标签冲突或算子缺失时暂停。
- 生成逐阶段和整体结构化报告。
- 将失败样本重新加入待处理队列。

### 6. 人类确认点

| 场景 | Agent 行为 |
|---|---|
| 质检失败率超阈值 | 保存 checkpoint，停止标注与导出 |
| 自定义模型缺失 | 不自动选择替代模型，等待确认 |
| 标注冲突比例超阈值 | 将样本标为待复核 |
| 高风险机器人动作 | 必须通过安全校验；必要时人工确认 |
| 法规或隐私敏感数据 | 阻止导出，进入合规审核队列 |

---

## (f) 技术选型与依赖清单

以下为建议基线。具体补丁版本应在兼容性验证后锁定，不建议生产环境直接跟随最新版本。

| 类别 | 推荐组件 | 版本建议 | 选择理由 |
|---|---|---|---|
| 操作系统 | Ubuntu LTS | 22.04 或 24.04 | 驱动、ROS、CUDA 兼容性成熟 |
| Python | CPython | 3.11.x | 兼顾新特性和主流 AI 生态兼容性 |
| GPU 运行时 | CUDA/cuDNN | CUDA 12.4 系列 | 与 PyTorch 和主流推理框架兼容 |
| 深度学习 | PyTorch | 2.5.x 基线 | 生态完整，便于本地训练和 ONNX/TensorRT 导出 |
| 训练封装 | PyTorch Lightning / Accelerate | 2.x / 1.x | 支持单机多卡和混合精度 |
| 图像处理 | OpenCV / Pillow | 4.10.x / 11.x | 覆盖解码、几何变换和基础质量检测 |
| 视频处理 | FFmpeg | 6.1 LTS 或以上 | 本地音视频抽取、转码和帧同步成熟 |
| 音频处理 | librosa / soundfile | 0.10.x / 0.12.x | 音频特征和质量分析方便 |
| 语音识别 | faster-whisper | 1.x，模型 large-v3 | 本地推理效率较高，支持词级时间戳 |
| VAD | Silero VAD | 5.x | 轻量、CPU 可运行、适合流式切片 |
| 图像标注 | SAM 2 / 2.1 + Grounding DINO | 锁定验证版本 | 支持目标检测、分割和开放词汇标注 |
| 多模态理解 | Qwen-VL 系列本地权重 | 由兼容性测试确定 | 中文和视觉指令理解适合本地部署 |
| 文本模型 | 本地 7B–14B 指令模型 | 量化版本锁定 | 用于意图解析、数据摘要和标签辅助 |
| VLA 基线 | OpenVLA-OFT 或 π0/π0.5 适配器 | 通过 Adapter 隔离 | 支持动作块和视觉语言动作联合建模 |
| 推理运行时 | vLLM 或 TensorRT-LLM | 固定兼容补丁版本 | 提高本地 LLM/VLM 推理吞吐 |
| 模型交换 | ONNX / TensorRT | ONNX 1.17+ / TensorRT 10.x | 便于 CPU/GPU 部署和性能优化 |
| 数据表 | Polars / PyArrow | 1.x / 17.x | 高性能列式处理和 Parquet 支持 |
| 查询与索引 | DuckDB | 1.x | 单机元数据查询简单，无需外部数据库 |
| 配置管理 | Hydra / OmegaConf | 1.3.x | 支持组合配置、实验覆盖和 YAML 配置 |
| API | FastAPI + Pydantic | 0.115.x / 2.x | 类型校验、OpenAPI 和本地服务部署方便 |
| 任务调度 | Celery + Redis 或 Ray | 5.x / 2.x | 单机阶段队列、重试和并行处理 |
| 机器人中间件 | ROS 2 Humble 或 Jazzy | 按硬件支持选择 | 标准化的传感器、TF 和执行接口 |
| 仿真 | MuJoCo / Isaac Sim / ManiSkill | 3.x / 4.x / 3.x | 覆盖快速物理验证、高保真感知和操作基准 |
| 实验管理 | MLflow | 2.x | 跟踪模型、指标、参数和产物 |
| 数据版本 | DVC + Git LFS | 3.x / 最新兼容版 | 数据集版本化和血缘管理 |
| 日志与指标 | OpenTelemetry + Prometheus | 稳定版本 | 本地可观测性和后续水平扩展 |
| 交互界面 | FastAPI + React 或 Streamlit | 按团队栈选择 | 本地审核、数据浏览和任务触发 |

### 依赖选择原则

- 核心数据处理只依赖 NumPy、Pillow、PyArrow、Polars 等稳定组件。
- 重型视觉、语音和 VLA 模型按需加载，避免所有任务占用 GPU。
- 模型权重不写入代码仓库，通过本地模型仓库和校验和引用。
- 对外接口使用 Schema 校验，避免算子升级改变数据字段。
- 任何新模型必须通过固定评测集、延迟和显存测试后才能替换默认版本。

---

## (g) 开发阶段划分与里程碑

建议团队规模为 4–6 人，总周期约 **20–24 周**。部分阶段可并行。

| 阶段 | 预计工期 | 负责人角色 | 主要交付物 | 验收标准 |
|---|---:|---|---|---|
| P0 需求与架构验证 | 2 周 | 技术负责人、机器人架构师 | 场景清单、数据契约、接口草案、技术验证报告 | 四类模态样本可采集；数据契约评审通过 |
| P1 数据接入与存储 | 3 周 | 数据平台工程师、ROS 工程师 | 模态适配器、原始数据湖、元数据 catalog | 四模态可入库；损坏文件可隔离；样本可追溯 |
| P2 清洗、质检与标注 | 5 周 | 数据工程师、CV 工程师、音频工程师 | 清洗算子、QC 指标、ASR、视觉和文本标注器 | 自动化处理成功；阈值可配置；异常报告完整 |
| P3 对齐与融合 | 3 周 | 多模态算法工程师 | 时间同步器、TF 对齐器、融合 Schema | 音视频 P95 偏差 ≤50 ms；缺失和时钟异常可识别 |
| P4 数据集与训练接口 | 3 周 | 数据平台工程师、MLOps 工程师 | Parquet/JSONL 数据集、schema、版本管理 | 可生成训练集和验证集；可复现相同数据版本 |
| P5 Agent 闭环 | 4 周 | Agent 工程师、机器人算法工程师 | 感知-决策-执行服务、技能接口、安全门 | 仿真中完成固定任务；安全拒绝路径 100% 覆盖 |
| P6 仿真与 Sim2Real | 4 周 | 机器人算法工程师、QA | 仿真评测、域随机化、真机小规模试验 | 仿真和真机指标可比较；失败样本自动回流 |
| P7 试点与工程加固 | 3 周 | 技术负责人、MLOps、安全负责人 | 单机部署包、监控面板、运维手册 | 连续运行稳定；数据、模型和报告可回滚 |

### 里程碑验收门

| 里程碑 | 必须通过的条件 |
|---|---|
| M1 数据可接入 | 图像、语音、文本、传感器时序数据各至少 100 个样本可入库 |
| M2 数据可处理 | 清洗、质检、标注、对齐全流程可通过配置运行 |
| M3 数据可训练 | 导出的数据集可被训练脚本稳定读取 |
| M4 Agent 可闭环 | 仿真中完成至少 3 个结构化任务，并能识别失败 |
| M5 真机可试点 | 安全限制、人工接管、急停和失败回收均通过测试 |

上述数量是首轮验收建议，不代表已有实验结论；最终应依据任务复杂度和资源调整。

---

## (h) 风险识别与应对措施

| 风险 | 影响 | 触发信号 | 应对方案 |
|---|---|---|---|
| 多传感器时钟漂移 | 样本错位，训练标签错误 | 对齐偏差 P95 上升 | 硬件触发、PTP、时间戳审计和最大偏差门控 |
| 标注噪声和标签漂移 | 策略学习错误行为 | 模型版本切换后标签分布突变 | 固定标注 schema、分层抽检、人工复核和版本锁定 |
| 训练集与真机分布偏差 | 真机成功率下降 | 仿真指标高、真机指标低 | 域随机化、失败数据回流和在线分布监测 |
| 数据隐私 | 语音、画面和轨迹泄露 | 导出包含人脸、声音或工位信息 | 本地化、访问控制、脱敏、保留周期和审计 |
| GPU 资源不足 | 标注和 VLA 推理阻塞 | 队列积压、延迟上升 | 模型量化、分时 GPU、批处理和模型卸载 |
| 标注模型许可不清 | 无法商用或再分发 | 权重和依赖许可限制 | 建立模型许可证清单，优先选择明确许可的模型 |
| 数据规模增长过快 | 存储和查询成本高 | 原始视频占比高、重复数据多 | 分级存储、去重、保留策略和冷热数据分离 |
| VLA 输出不安全 | 碰撞或设备损坏 | 动作超限、置信度低、状态退化 | 独立安全控制器、动作限幅、人工接管和急停 |
| 失败样本被丢弃 | 无法学习纠错行为 | accepted 数据比例异常高 | 保留失败 episode，单独构建恢复和纠错数据集 |
| 依赖版本漂移 | 结果不可复现 | 同输入结果变化 | lockfile、容器镜像、模型校验和与回归测试 |

### 真机安全边界

方案中的轨迹长度、时间单调性和动作格式检查只属于数据质检，不构成机器人安全证明。真机部署前必须另行完成：

- 关节、速度、加速度、力矩和工作空间限制。
- 相机、IMU、关节编码器的标定和时延验证。
- 急停、人工接管和通信中断保护。
- VLA 输出异常、传感器退化和模型服务超时测试。

---

## (i) 前瞻性技术演进路线

### 1. 近两年技术趋势判断（2024–2026）

以下为工程方向判断，不作为特定模型性能结论：

| 趋势 | 对数据平台的影响 | 方案中的预留 |
|---|---|---|
| VLA 从研究原型走向工程化 | 数据单位从单帧图像转向 `instruction + observation + action chunk` | 统一动作块接口和 episode schema |
| 动作扩散、流匹配和动作块预测 | 需要连续轨迹、时间戳和动作频率元数据 | `ActionCodec` 和时间戳适配层 |
| 世界模型用于预测和评测 | 需要状态、动作、未来轨迹和视频预测数据 | `WorldModelAdapter.rollout()` 接口 |
| 仿真到现实迁移增强 | 仿真数据、域随机化配置和真机失败样本必须统一管理 | 数据集记录 `source=sim/real` 和 `domain_params` |
| 数据质量重于数据数量 | 需要失败样本、人工纠错和恢复数据 | quarantine、失败样本库和主动学习队列 |
| 多模态基座模型融合视觉、语言和动作 | 需要多模态 token 和样本级对齐质量 | token 级融合接口和质量分数过滤 |
| 跨机器人形态复用 | 需要统一动作空间和 embodiment 描述 | `embodiment_adapter` 和归一化动作 schema |
| Agent 工具调用和结构化推理增强 | 需要可审计的计划、工具调用和结果 | 结构化计划、日志和人工确认节点 |
| 触觉、语音和长时序记忆加入闭环 | 需要更高采样率、多时间尺度和隐私处理 | 流式适配器、时间分层和多级存储 |

### 2. 1–3 年演进路线

| 时间 | 路线目标 | 关键交付物 | 预留接口 |
|---|---|---|---|
| 0–1 年 | 建立稳定的数据平台和 VLA 推理基线 | 四模态数据集、数据质量体系、离线 VLA 评测、失败回流 | `PolicyAdapter`、`DatasetRecord`、`ActionCodec` |
| 1–2 年 | 引入世界模型辅助评测和主动学习 | 世界模型 shadow rollout、仿真合成数据、主动采样队列 | `WorldModelAdapter`、`SimulationAdapter` |
| 2–3 年 | 构建跨形态、多机器人的数据飞轮 | 跨机器人数据管理、持续训练、自动化回归和模型灰度发布 | `EmbodimentAdapter`、`ModelRegistry`、`RolloutStore` |

### 3. 建议预留的接口

```python
class PolicyAdapter:
    def act(self, observation, instruction) -> ActionChunk:
        ...

class WorldModelAdapter:
    def rollout(self, state, actions, horizon) -> FutureTrajectory:
        ...

class EmbodimentAdapter:
    def normalize_state(self, raw_state) -> UnifiedState:
        ...

    def denormalize_action(self, action) -> RobotCommand:
        ...

class AnnotationAdapter:
    def annotate(self, asset, schema) -> Annotation:
        ...
```

### 4. 演进原则

1. **先保证数据正确，再提升模型能力**：没有可靠 episode 和评测，不扩大 VLA 规模。
2. **模型与数据协议解耦**：VLA、世界模型或仿真器替换不应改变底层数据集。
3. **失败数据永久保留**：失败、恢复和人工纠错数据是后续能力提升的核心资产。
4. **仿真与真机共用 schema**：通过 source、domain 和 embodiment 元数据区分，而不是建立两套数据格式。
5. **保持本地可运行基线**：即使未来接入分布式训练，单机仍应能完成数据检查、报告和模型回滚。

---

## 关键决策摘要

| 优先级 | 决策 |
|---|---|
| P0 | 数据 Agent 不直接控制电机，实时安全控制由独立控制器承担 |
| P0 | 原始数据不可变，清洗和标注结果均保存为版本化派生资产 |
| P0 | episode 是训练、评测和失败回流的一等数据对象 |
| P1 | VLA、世界模型、仿真器和标注模型均通过 Adapter 隔离 |
| P1 | 时间、空间和语义对齐质量必须量化并写入样本元数据 |
| P1 | 失败、恢复和人工纠错样本必须保留，构建独立回流队列 |
| P2 | 先完成高质量数据闭环和小模型基线，再扩大 VLA 训练规模 |
