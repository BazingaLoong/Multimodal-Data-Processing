# P3 多模态数据清洗实施规范（已由独立开发手册替代）

> 本版本把标准化、质检、隐私处理和其他预处理内容纳入了 P3，清洗边界过宽。
> 新的开发依据为 [P3 多模态数据清洗独立开发手册](./p3-data-cleaning-independent-development-manual.md)。

## 1. 文档目的与阶段边界

本文档将“P3 多模态数据清洗”定义为可直接拆分为开发任务的实施规范。文档中的 P3 是数据生命周期的清洗阶段编号；主方案中的里程碑 P3 仍是“对齐与融合”，两者不是同一编号体系。

### 1.1 P3 的输入

- 已完成接入并登记到 episode 清单的原始资产。
- 原始文件、来源 URI、采集时间、传感器元数据、校验和。
- `robot_id`、`episode_id`、`embodiment_type`、标定版本等基础信息。
- P3 清洗配置和 P3 算子版本。

### 1.2 P3 的输出

- 可进入标注或对齐阶段的标准化资产。
- 每资产的质量指标、校验和、清洗血缘和处理状态。
- 清洗清单 `clean_manifest.jsonl`。
- 隔离清单 `quarantine_manifest.jsonl`。
- 每个 episode 的完整性摘要。
- 可机器读取和人工审阅的清洗报告。

### 1.3 P3 不负责的工作

| 不属于 P3 | 所属阶段 | 原因 |
|---|---|---|
| 目标检测、分割和语义标签 | 自动标注 | 清洗应尽量保持内容语义中立 |
| ASR 转写和说话人识别 | 自动标注 | 转写属于语义生成，不是格式修复 |
| 多传感器高频插值对齐 | 融合与对齐 | 清洗阶段不得改变原始时间信息 |
| 相机、IMU 和关节标定 | 标定/接入 | 清洗只能验证标定元数据是否完整 |
| VLA 训练集采样和难例挖掘 | 数据集构建 | 清洗先产出一致、可追溯的数据基础 |
| 模型训练和调参 | 训练阶段 | 清洗不根据模型结果反向删除正常数据 |

### 1.4 核心原则

1. **原始数据不可变**：清洗只能生成派生资产，不覆盖原始文件。
2. **失败关闭**：无法证明数据有效时默认隔离，不默认放行。
3. **先验证后转换**：先完成文件、schema、时间和单位验证，再执行格式转换。
4. **先规范化后去重**：哈希和相似度必须在稳定规范格式上计算。
5. **先单模态后跨模态**：先完成每类资产清洗，再检查 episode 内部完整性。
6. **非破坏性修复**：降低噪声、裁剪和脱敏必须形成版本化派生资产。
7. **确定性执行**：相同输入、配置、算子版本和随机种子必须产生相同指纹。
8. **全链路可审计**：每个资产必须记录来源、算子、参数、耗时、错误和校验和。
9. **数据集级决策延后**：单文件无法判断的重复、缺失和失败率，放到批次级处理。
10. **失败默认保留证据**：隔离资产保留原始引用、错误码和可恢复元数据。

---

## 2. 总体执行顺序

### 2.1 标准流程

```mermaid
flowchart TD
    A[冻结输入快照] --> B[任务级预检]
    B --> C[资产盘点与幂等键生成]
    C --> D[文件探测与解码验证]
    D -->|失败| Q[隔离队列]
    D --> E[模态专属规范化]
    E -->|失败| Q
    E --> F[非破坏性修复与隐私策略]
    F -->|失败| Q
    F --> G[指纹、校验和与基础质量指标]
    G --> H[数据集级重复检测]
    H --> I[每资产最终质检]
    I --> J[Episode 完整性与跨模态一致性检查]
    J --> K[批次质量门控]
    K -->|通过| L[原子发布 clean 资产与 manifest]
    K -->|不通过| M[人工确认或 quarantine]
    L --> N[写血缘、日志和清洗报告]
    Q --> M
    M --> N
```

### 2.2 严格执行顺序及理由

| 顺序 | 阶段 | 输入 | 输出 | 为什么必须在此位置 |
|---:|---|---|---|---|
| S0 | 冻结输入快照 | 原始目录或对象存储清单 | 快照 ID、不可变资产清单 | 防止清洗期间源文件被覆盖，保证复现 |
| S1 | 任务级预检 | 快照、配置、算子注册表 | 执行计划、算子版本、资源预算 | 尽早发现缺算子、非法阈值和存储不足 |
| S2 | 资产盘点与幂等键 | 快照资产 | `asset_key`、`task_key` 和状态 | 支持断点续跑，避免重复清洗 |
| S3 | 文件探测与解码验证 | 原始资产 | 真实 MIME、流信息、可解码状态 | 扩展名不可信，必须先验证内容 |
| S4 | 模态专属规范化 | 已验证资产 | 标准格式资产 | 后续指标和去重必须基于统一表示 |
| S5 | 非破坏性修复与隐私处理 | 标准资产 | 修复版或脱敏版派生资产 | 必须先标准化，才能应用正确策略 |
| S6 | 指纹、校验和、基础指标 | 标准派生资产 | SHA-256、dHash、谱指纹、统计指标 | 数据集级去重和质检需要统一指纹 |
| S7 | 数据集级重复检测 | 全部资产指纹 | `duplicate_of`、重复组 | 单资产处理时没有全局信息 |
| S8 | 每资产最终质检 | 指标、重复关系、错误 | `pass/fail/manual_review` | 所有单项信息齐全后才能做最终判定 |
| S9 | Episode 完整性与跨模态检查 | 每资产结果 | episode 完整性分数和缺失项 | 需要先知道每个资产是否可用 |
| S10 | 批次质量门控 | 资产和 episode 结果 | accepted/quarantine/待确认 | 只有在完整批次统计后才能执行人工门控 |
| S11 | 原子发布与报告 | 最终路由结果 | clean manifest、报告和血缘 | 避免中间产物被下游误读 |

### 2.3 批处理并行策略

```text
第一遍：按资产并行执行 S3–S6
第二遍：对第一遍结果串行执行 S7 全局去重
第三遍：并行执行 S8 最终质检
第四遍：按 episode 分组执行 S9
第五遍：批次级执行 S10–S11
```

可并行条件：

- 同一资产内不得并行执行依赖前一步结果的清洗操作。
- 图像、音频、文本和传感器资产可以按模态使用独立 worker。
- 去重必须等当前批次所有相关资产完成 S6。
- 批次质量门控不得在单个 worker 内独立触发，否则会重复暂停。

---

## 3. 统一数据契约

### 3.1 RawAsset

```json
{
  "asset_id": "ep001_camera_front_0001",
  "episode_id": "ep001",
  "modality": "image",
  "source_uri": "raw/ep001/camera_front/frame_0001.png",
  "source_checksum": "sha256:...",
  "timestamp_start_ns": 1730000000000000000,
  "timestamp_end_ns": 1730000000033333333,
  "sensor_metadata": {
    "camera_id": "front",
    "frame_id": "camera_link",
    "calibration_version": "calib-2026-01"
  },
  "schema_version": "raw-asset-v1"
}
```

### 3.2 CleanedAsset

```json
{
  "asset_id": "ep001_camera_front_0001",
  "episode_id": "ep001",
  "modality": "image",
  "status": "quality_passed",
  "source_uri": "raw/ep001/camera_front/frame_0001.png",
  "clean_uri": "work/clean/ep001/ep001_camera_front_0001/image.png",
  "source_checksum": "sha256:...",
  "clean_checksum": "sha256:...",
  "metadata": {
    "width": 1280,
    "height": 720,
    "color_space": "sRGB",
    "dhash": "..."
  },
  "qc": {
    "passed": true,
    "checks": {},
    "metrics": {},
    "warnings": []
  },
  "lineage": {
    "cleaner_version": "p3-v1.0.0",
    "config_hash": "sha256:...",
    "operator": "image_default_v1",
    "attempts": 1
  },
  "errors": []
}
```

### 3.3 状态机

```text
raw
→ validated
→ normalized
→ repaired
→ fingerprinted
→ quality_passed | quarantined | dropped | manual_review
```

状态约束：

- 只有 `quality_passed` 可以进入标注和对齐。
- `quarantined` 必须包含至少一个错误码或失败检查项。
- `dropped` 只允许在显式配置 `on_error=drop` 时出现。
- `manual_review` 不得被下游当作 accepted 数据使用。
- 状态回退必须创建新任务版本，不允许原地覆盖。

### 3.4 幂等键

```text
asset_key = sha256(source_checksum + episode_id + asset_id)
task_key = sha256(
    asset_key
    + cleaner_version
    + canonical_json(clean_config)
    + operator_version
    + model_version_if_any
)
```

重跑时先查询 `task_key`：

- 产物存在且清单校验和一致：复用产物并记录 `cache_hit`。
- 产物存在但校验和不一致：不覆盖，标记 `stale_output` 并重新执行到新版本目录。
- 上游源文件变化：生成新的 `asset_key`，不能沿用旧结果。

---

## 4. 各步骤详细定义

### S0：冻结输入快照

实现要求：

1. 扫描输入根目录，拒绝绝对路径越界和指向输入目录外的符号链接。
2. 计算每个文件的 SHA-256。
3. 生成只读 `snapshot_manifest.jsonl`。
4. 记录创建时间、数据版本、输入根路径和设备 ID。
5. P3 后续只允许读取快照清单中的资产。

失败处理：源文件在扫描过程中发生变化时，暂停本批次并重新生成快照。

### S1：任务级预检

必须检查：

- 四类模态的清洗算子是否已注册。
- 配置中的阈值类型和边界是否合法。
- 图像解码、FFmpeg、音频库、Parquet 写入依赖是否存在。
- 输出目录是否非空；非空目录不得覆盖。
- GPU 或 CPU 资源预算是否满足当前批次。
- 标定版本、单位和时间基元数据是否存在。
- 隐私策略是 `audit_only`、`redact` 还是 `block`。

预检失败时不得启动部分资产清洗，避免产生半成品。

### S2：资产盘点与幂等检查

处理内容：

- 按 `episode_id → modality → asset_id` 排序。
- 识别未知扩展名，但以文件探测结果为准。
- 校验重复 `asset_id`。
- 生成 `asset_key` 和 `task_key`。
- 查询已有清洗结果。
- 将资产标记为 `queued`、`cache_hit` 或 `invalid_manifest`。

失败处理：重复 `asset_id` 是 manifest 错误，整个相关 episode 进入 `manual_review`。

### S3：文件探测与解码验证

处理内容：

1. 使用 MIME/魔数探测，不只依赖扩展名。
2. 对图像验证文件尾、尺寸和解码完整性。
3. 对音频/视频验证流、编码、采样率、时长和帧数。
4. 对文本尝试严格 UTF-8 解码，再按配置尝试 GB18030。
5. 对 Parquet/CSV 验证 schema、列类型和文件完整性。
6. 设置解码资源上限，识别超大图像和压缩炸弹。

输出：`DecodeInfo`，包括真实 MIME、编码、分辨率、时长、采样率、帧数、流信息和警告。

### S4：模态专属规范化

规范化必须满足：

- 只改变表示形式，不改变业务语义。
- 规范格式由配置固定，禁止由扩展名自动决定。
- 每次规范化生成新的 SHA-256。
- 原始文件和规范化文件之间的关系写入 lineage。

各模态规范目标：

| 模态 | 规范目标 |
|---|---|
| 图像 | RGB、正确 EXIF 方向、PNG 无损派生 |
| 语音 | float32 解码验证；默认生成 16 kHz 单声道 WAV |
| 文本 | UTF-8、Unicode NFC、标准换行 |
| 传感器 | 统一列名、单位、时间戳类型和 Parquet schema |

### S5：非破坏性修复与隐私处理

允许的修复：

- 音频去直流偏移。
- 音频可选高通滤波或降噪派生。
- 图像 alpha 合成到白色背景。
- 文本控制字符清理。
- 传感器非有限值删除或掩码。
- 配置要求的 PII 脱敏。

禁止的隐式修复：

- 不得默认改写文本语义或替换同义词。
- 不得默认裁剪图像任务区域。
- 不得默认对传感器数据插值。
- 不得静默删除语音片段或人脸区域。
- 不得使用模型猜测缺失传感器单位。

### S6：指纹、校验和与基础指标

必须生成：

- 内容 SHA-256。
- 图像 dHash/pHash。
- 文本规范化文本哈希。
- 音频时长、采样率、谱指纹或波形哈希。
- 传感器 schema 哈希和 episode 数值摘要。

文件校验和用于完整性检查，感知哈希用于相似重复检测，两者不可互相替代。

### S7：数据集级重复检测

执行顺序：

1. 完全相同 SHA-256 先分组。
2. 再对同模态候选执行近重复比较。
3. 记录 `duplicate_group_id` 和 `duplicate_of`。
4. 默认保留最早入库资产，其余标记重复。
5. 不物理删除重复原始数据。

### S8：每资产最终质检

最终质检需要同时考虑：

- S3 解码结果。
- S4 规范化警告。
- S5 修复记录。
- S6 统计指标。
- S7 重复关系。
- 配置要求的隐私和合规策略。

输出 `passed`、`failures`、`warnings`、`metrics` 和 `recommended_action`。

### S9：Episode 完整性与跨模态检查

检查内容：

- 必需模态是否齐全。
- 各模态有效时间范围是否相交。
- 时间基和单位是否一致。
- 标定版本是否一致。
- 文本是否覆盖有效动作区间。
- 传感器与图像时间跨度过大时是否标记风险。

注意：P3 只检查一致性和完整性，不执行插值或深度融合。

### S10：批次质量门控

按以下顺序判定：

1. 计算资产失败率和 episode 失败率。
2. 计算必修模态缺失率。
3. 比较配置阈值。
4. 低于阈值：发布 accepted 和 quarantine 子集。
5. 高于阈值且未获授权：保存 checkpoint，状态为 `needs_confirmation`。
6. 人工授权后：继续发布，但报告必须突出异常。

### S11：原子发布与报告

发布顺序：

1. 写入临时目录 `export.tmp`。
2. 写入所有资产和 manifest。
3. 校验 manifest 中所有 SHA-256。
4. 使用原子 rename 切换到正式目录。
5. 写 `clean_manifest.jsonl`、`quarantine_manifest.jsonl` 和 `dataset.json`。
6. 最后写 JSON/Markdown 报告和批次完成事件。

---

## 5. 图像清洗规格

### 5.1 执行顺序

1. 文件探测。
2. 解码验证。
3. EXIF 方向校正。
4. 颜色空间规范化。
5. 透明通道处理。
6. 写入无损 PNG 派生资产。
7. 计算 dHash、SHA-256 和质量指标。
8. 数据集级重复检测。
9. 最终质检和路由。

### 5.2 指标与默认阈值

| 检查项 | 计算方式 | 默认值 | 建议范围 | 处置 |
|---|---|---:|---:|---|
| 解码完整性 | 完整解码全部像素 | 必须通过 | 无 | 失败隔离 |
| 最小宽度/高度 | 像素尺寸 | 64/64 | 32–512 | 失败隔离 |
| 最大宽度/高度 | 像素尺寸 | 16384 | 4096–32768 | 防止解压炸弹 |
| 清晰度 | 灰度边缘图方差 | 8.0 | 2–50 | 小于阈值隔离或降级 |
| 对比度 | 灰度标准差 | 5.0 | 2–30 | 小于阈值隔离 |
| 暗像素比例 | 灰度 <10 的像素占比 | 0.95 | 0.5–0.999 | 超阈值隔离 |
| 重复距离 | dHash 汉明距离 | 2 | 0–8 | 标记重复 |

阈值必须按相机型号和场景通过标定集调整。不能直接把同一阈值用于室内、室外、主动红外和深度相机。

### 5.3 理由

- 先校正 EXIF，否则后续清晰度和场景坐标会因方向错误失真。
- 转 sRGB 派生图可避免不同相机输入到模型时颜色分布不一致。
- PNG 作为无损清洗基线，便于复现实验；训练时再按性能要求生成 JPEG/WebP 版本。
- dHash 只能在方向和颜色规范后计算，否则同图不同方向会被误判为不同数据。

### 5.4 伪代码

```python
def clean_image(asset, config):
    info = probe_image(asset.source_uri)
    require(info.decodable, "E_IMAGE_DECODE")
    require(
        info.width <= config.image.max_width
        and info.height <= config.image.max_height,
        "E_IMAGE_RESOURCE_LIMIT"
    )

    image = decode_image(asset.source_uri)
    image = apply_exif_orientation(image)
    image = convert_to_srgb(image)
    image = flatten_alpha(image, background=config.image.alpha_background)

    output = config.image.output_root / asset.asset_id / "image.png"
    atomic_write_image(output, image, format="PNG")

    metrics = compute_image_metrics(image)
    fingerprint = dhash(image)
    checksum = sha256_file(output)

    return ImageCleanResult(
        clean_uri=output,
        clean_checksum=checksum,
        fingerprint=fingerprint,
        metrics=metrics
    )
```

---

## 6. 语音清洗规格

### 6.1 执行顺序

1. 探测容器、音频流、编码、采样率和声道。
2. 完整解码到 float32 PCM。
3. 校验时间戳、时长和采样连续性。
4. 计算削波、静音、SNR、DC 偏移和有效语音指标。
5. 按配置执行非破坏性 DC 校正或降噪派生。
6. 生成 16 kHz 单声道规范 WAV。
7. 生成 VAD 片段和时间区间。
8. 计算波形哈希或音频指纹。
9. 数据集级重复检测。
10. 最终质检和路由。

### 6.2 指标与默认阈值

| 检查项 | 默认值 | 建议范围 | 处置 |
|---|---:|---:|---|
| 可解码音频流 | 必须存在 | 无 | 失败隔离 |
| 最短时长 | 0.1 s | 0.05–1 s | 失败隔离 |
| 削波比例 | ≤0.01 | 0–0.05 | 超限隔离或警告 |
| 有效语音比例 | ≥0.01 | 0–0.2 | 全静音隔离 |
| 估算 SNR | ≥5 dB | 0–20 dB | 低于阈值弱标签/隔离 |
| 最大 DC 偏移 | 0.02 | 0.005–0.1 | 生成校正派生版 |
| 规范化采样率 | 16000 Hz | 8000–48000 | 按模型要求调整 |

### 6.3 理由

- 先完整解码可发现截断文件和编码器异常。
- 保留原始采样率，同时生成 16 kHz 单声道版本，兼顾质量审计和 ASR 输入统一。
- VAD 只切分时间区间，不把静音删除作为唯一原始资产。
- 降噪默认关闭，避免破坏触觉音频、碰撞声和真实环境噪声线索。
- ASR 不放入 P3，确保清洗失败与识别错误可以分开定位。

### 6.4 伪代码

```python
def clean_audio(asset, config):
    probe = ffprobe_audio(asset.source_uri)
    require(probe.has_audio_stream, "E_AUDIO_STREAM_MISSING")

    samples, sample_rate = decode_audio_float32(asset.source_uri)
    require(monotonic_or_recoverable(samples.timebase), "E_AUDIO_TIMEBASE")

    metrics = compute_audio_metrics(samples, sample_rate)
    repaired = samples
    if config.audio.remove_dc_offset:
        repaired = remove_dc_offset(repaired)
    if config.audio.denoise.mode == "derivative":
        repaired = denoise(repaired, config.audio.denoise)

    normalized, target_rate = resample_and_downmix(
        repaired,
        target_rate=config.audio.target_sample_rate,
        channels=1
    )
    output = config.audio.output_root / asset.asset_id / "audio.wav"
    atomic_write_wav(output, normalized, target_rate)

    segments = run_vad(normalized, target_rate, config.audio.vad)
    fingerprint = compute_audio_fingerprint(normalized, target_rate)
    return AudioCleanResult(
        clean_uri=output,
        voice_segments=segments,
        fingerprint=fingerprint,
        metrics=metrics
    )
```

---

## 7. 文本清洗规格

### 7.1 执行顺序

1. 严格解码和编码检测。
2. Unicode NFC 规范化。
3. BOM、控制字符和不可见字符清理。
4. 换行和空白规范。
5. 敏感信息策略。
6. 语言、长度、乱码和重复度指标。
7. 精确哈希和近重复候选。
8. 数据集级去重。
9. 最终质检和路由。

### 7.2 清洗边界

允许：

- 移除 `\x00` 等非法控制字符。
- 统一 CRLF/CR 为 LF。
- 去除行尾空白。
- 合并完全相同且连续的空白块，前提是配置明确启用。
- 按策略将邮箱、电话号码和人员标识替换为占位符。

禁止：

- 同义词替换。
- 自动纠错。
- 自动补全缺失句子。
- 使用 LLM 改写指令。
- 在未记录原文派生关系的情况下删除敏感片段。

### 7.3 指标与默认阈值

| 检查项 | 默认值 | 建议范围 | 处置 |
|---|---:|---:|---|
| 最短字符数 | 2 | 1–20 | 失败隔离 |
| 最长字符数 | 1,000,000 | 可配置 | 拆分或隔离 |
| 替换字符比例 | ≤0.01 | 0–0.05 | 超限隔离 |
| 唯一词元比例 | ≥0.03 | 0–0.2 | 过低警告 |
| 语言白名单 | 不限制 | zh/en/… | 不在白名单时隔离 |
| 完全重复 | 标记 | 无 | quarantine 或 weak_label |
| 近重复相似度 | ≥0.90 | 0.8–0.99 | 默认只警告 |

### 7.4 伪代码

```python
def clean_text(asset, config):
    text, encoding = decode_text_strict(asset.source_uri, config.text.encodings)
    text = unicodedata.normalize("NFC", text)
    text = remove_bom(text)
    text = remove_control_characters(text, keep={"\n", "\t"})
    text = normalize_line_endings(text, target="\n")

    if config.text.collapse_whitespace:
        text = collapse_consecutive_whitespace(text)

    privacy = apply_privacy_policy(text, config.privacy)
    metrics = compute_text_metrics(privacy.text)

    output = config.text.output_root / asset.asset_id / "text.txt"
    atomic_write_text(output, privacy.text + "\n")

    return TextCleanResult(
        clean_uri=output,
        fingerprint=sha256(privacy.text),
        metrics=metrics,
        privacy_actions=privacy.actions
    )
```

---

## 8. 传感器时序数据清洗规格

### 8.1 执行顺序

1. 解析 schema、字段、单位和采样率。
2. 验证时间戳单调、重复和异常跳变。
3. 检查 NaN、Inf、空列和类型错误。
4. 检查关节、力矩、IMU、触觉等物理边界。
5. 计算采样间隔、抖动、丢帧、速度和变化率。
6. 生成缺失掩码和异常掩码。
7. 写入标准 Parquet。
8. 计算 schema 哈希和 episode 摘要。
9. 数据集级去重。
10. 最终质检和路由。

### 8.2 默认标准 schema

```text
timestamp_ns: int64
sequence_id: int64 optional
joint_position: float32[]
joint_velocity: float32[] optional
joint_effort: float32[] optional
imu_angular_velocity: float32[3] optional
imu_linear_acceleration: float32[3] optional
gripper_position: float32 optional
tactile: float32[] optional
valid_mask: bool
interpolated_mask: bool
```

字段不存在时不得自动创建数值列；应由 modality profile 明确哪些字段必需、哪些可选。

### 8.3 指标与默认阈值

| 检查项 | 默认值 | 建议范围 | 处置 |
|---|---:|---:|---|
| 时间戳单调 | 必须通过 | 无 | 失败隔离 |
| 重复时间戳比例 | 0 | 0–0.001 | 超限隔离或按策略去重 |
| 非有限值比例 | 0 | 0–0.01 | 超限隔离 |
| 采样间隔抖动 CV | ≤0.20 | 0.05–0.5 | 超限警告/隔离 |
| 最大丢帧间隔 | ≤2×中位采样周期 | 1.5×–5× | 标记 gap |
| 物理边界违规 | 0 | 按设备定义 | 强制人工检查 |
| 单位缺失 | 0 | 无 | 算子缺失，暂停 |
| 默认插值 | 关闭 | 关闭/仅在派生流开启 | 原始值不得被替换 |

### 8.4 缺失值处理顺序

1. 原始流保留 NaN 和缺失区间。
2. 生成 `valid_mask`。
3. 对瞬时非有限值按配置执行受限插值，仅写入派生流。
4. 对超出最大 gap 的区间不做插值，标记 `gap_too_long`。
5. 对传感器物理越界不做插值，标记 `physical_violation`。
6. 下游对齐阶段可基于 `valid_mask` 决定是否采样。

### 8.5 伪代码

```python
def clean_sensor_series(asset, config):
    frame = read_timeseries(asset.source_uri)
    profile = resolve_sensor_profile(asset.sensor_metadata)
    validate_required_columns(frame, profile.required_columns)
    validate_units(frame, profile.units)

    frame = sort_by_timestamp(frame)
    require(is_strictly_monotonic(frame.timestamp_ns), "E_TIME_NON_MONOTONIC")

    frame["valid_mask"] = compute_valid_mask(frame, profile)
    frame["interpolated_mask"] = False

    gaps = detect_gaps(frame.timestamp_ns, profile.expected_rate_hz)
    physical = detect_physical_violations(frame, profile.limits)

    if config.sensor.write_derived_filled_stream:
        derived = bounded_interpolate(
            frame,
            max_gap=profile.max_gap_ns,
            skip_mask=physical
        )
        write_parquet(derived, role="derived_filled")

    output = config.sensor.output_root / asset.asset_id / "timeseries.parquet"
    atomic_write_parquet(output, frame)

    return SensorCleanResult(
        clean_uri=output,
        schema_hash=schema_hash(frame, profile),
        gaps=gaps,
        physical_violations=physical,
        metrics=compute_sensor_metrics(frame)
    )
```

---

## 9. 扩展模态清洗规则

若当前系统继续保留原有视频、点云和关节轨迹能力，建议按以下顺序实现：

| 模态 | 主要顺序 | 关键规则 |
|---|---|---|
| 视频 | 探测→解码验证→时间戳→关键帧/抽帧→规范化→重复检测→质检 | 不默认转码；逐帧解码验证；长视频按帧区间隔离，而非整段丢弃 |
| 点云 | 探测→字段/schema→有限值过滤→坐标单位→点数/范围→重复检测→质检 | 当前可支持 ASCII PCD/PLY/XYZ；二进制格式应作为独立算子 |
| 关节轨迹 | 解析→时间戳单调→单位/维度→有限值→步长/速度→重复检测→质检 | 缺失时间戳不默认伪造；单位错误必须隔离 |

这些模态可复用统一 `Cleaner`、`QualityEvaluator`、`Deduper` 和发布接口。

---

## 10. 数据集级去重规格

| 模态 | 完全重复 | 近重复 | 默认策略 |
|---|---|---|---|
| 图像 | SHA-256 | dHash 汉明距离 ≤2 | 保留首个，后续标记 duplicate |
| 音频 | SHA-256 | 谱指纹相似度 | 只标记，不自动删除 |
| 文本 | 规范化文本 SHA-256 | MinHash/SimHash ≥0.9 | 标记重复或近重复警告 |
| 传感器 | 原始 SHA-256 + schema hash | 默认不做近重复 | 防止高成本误判 |

去重原则：

- 原始资产永不物理删除。
- duplicate 关系必须双向可追溯。
- 同一 episode 的相似图像可能包含运动信息，不能仅凭图像相似度删除整帧。
- 只有配置允许时，重复资产才从 preferred training set 排除。
- `duplicate_of` 指向保留资产，同时保留 `duplicate_group_id`。

---

## 11. Episode 完整性与跨模态一致性

### 11.1 必需模态策略

```json
{
  "episode_requirements": {
    "vision_language_action": {
      "required": ["image", "text", "sensor_series"],
      "optional": ["audio"]
    },
    "voice_instruction": {
      "required": ["audio", "sensor_series"],
      "optional": ["image", "text"]
    }
  }
}
```

### 11.2 一致性检查

- 所有资产属于同一 `episode_id`。
- 同一 episode 的时间基和 clock domain 一致。
- 图像相机 ID 与标定版本可查询。
- 音频时间范围与 episode 有交集。
- 文本具有有效时间范围，或明确标记为 episode 级指令。
- 传感器单位与机器人 profile 一致。
- 必需模态中至少一个可靠资产可用。
- 跨模态时间范围完全无交集时标记 `E_MODALITY_NO_OVERLAP`。

P3 只标记问题，不做时间重采样。重采样和插值必须在对齐阶段生成新的派生数据。

---

## 12. 配置模板

```json
{
  "cleaning": {
    "schema_version": "p3-v1",
    "retry_count": 1,
    "on_error": "quarantine",
    "max_asset_failure_rate": 0.2,
    "max_episode_failure_rate": 0.15,
    "atomic_publish": true,
    "image": {
      "operator": "image_default_v1",
      "canonical_format": "png",
      "alpha_background": [255, 255, 255],
      "min_width": 64,
      "min_height": 64,
      "max_width": 16384,
      "max_height": 16384,
      "min_sharpness": 8.0,
      "min_contrast": 5.0,
      "max_dark_ratio": 0.95,
      "duplicate_hamming_distance": 2
    },
    "audio": {
      "operator": "audio_default_v1",
      "target_sample_rate": 16000,
      "channels": 1,
      "min_duration_sec": 0.1,
      "max_clipping_ratio": 0.01,
      "min_voice_ratio": 0.01,
      "min_snr_db": 5.0,
      "remove_dc_offset": true,
      "denoise": {
        "mode": "off",
        "operator": null
      },
      "vad": {
        "enabled": true,
        "min_speech_ms": 200,
        "min_silence_ms": 300
      }
    },
    "text": {
      "operator": "text_default_v1",
      "encodings": ["utf-8-sig", "utf-8", "gb18030"],
      "collapse_whitespace": false,
      "min_chars": 2,
      "max_chars": 1000000,
      "min_unique_token_ratio": 0.03,
      "max_replacement_char_ratio": 0.01,
      "near_duplicate_threshold": 0.9
    },
    "sensor_series": {
      "operator": "sensor_default_v1",
      "allowed_clock_domains": ["host_monotonic", "ptp", "device_monotonic"],
      "max_gap_factor": 2.0,
      "max_jitter_cv": 0.2,
      "max_nonfinite_ratio": 0.0,
      "write_derived_filled_stream": false,
      "column_mapping": {}
    },
    "privacy": {
      "mode": "audit_only",
      "redact_email": true,
      "redact_phone": true,
      "redact_person_id": false
    },
    "deduplication": {
      "enabled": true,
      "remove_from_preferred_training_set": true,
      "delete_duplicate_raw_asset": false
    }
  }
}
```

### 12.1 配置校验规则

- 所有比例必须在 `[0, 1]`。
- 所有尺寸、时长和阈值必须为非负数。
- `max_*` 不得小于对应 `min_*`。
- `on_error` 只能是 `quarantine` 或 `drop`。
- `denoise.mode=derivative` 时必须提供算子版本。
- `privacy.mode=redact` 时必须启用审计日志。
- 未识别字段拒绝启动，避免拼写错误被静默忽略。

---

## 13. 开发模块与接口

### 13.1 推荐目录

```text
embodied_clean/
  contracts.py
  orchestrator.py
  registry.py
  errors.py
  manifest.py
  config.py
  common/
    probe.py
    hashing.py
    timebase.py
    privacy.py
    atomic_io.py
    quality_gate.py
  modalities/
    base.py
    image.py
    audio.py
    text.py
    sensor_series.py
  dedup/
    exact.py
    image_hash.py
    audio_fingerprint.py
    text_similarity.py
  reporting/
    json_report.py
    markdown_report.py
```

### 13.2 统一接口

```python
class Cleaner(Protocol):
    modality: str
    operator_version: str

    def probe(self, asset: RawAsset) -> ProbeResult:
        ...

    def normalize(self, asset: RawAsset, probe: ProbeResult) -> NormalizedAsset:
        ...

    def repair(
        self,
        asset: RawAsset,
        normalized: NormalizedAsset,
        config: dict
    ) -> RepairedAsset:
        ...

    def measure(self, asset: RepairedAsset) -> QualityMetrics:
        ...


class Deduper(Protocol):
    modality: str

    def fingerprint(self, asset: RepairedAsset) -> Fingerprint:
        ...

    def compare(self, left: Fingerprint, right: Fingerprint) -> DuplicateDecision:
        ...


class QualityPolicy(Protocol):
    def evaluate(self, asset: CleanedAsset, config: dict) -> QualityResult:
        ...
```

### 13.3 编排器伪代码

```python
def run_cleaning_batch(episodes, config, registry, checkpoint):
    validate_config(config)
    registry.validate_required_operators(config)

    snapshot = freeze_input_snapshot(episodes)
    tasks = build_asset_tasks(snapshot, config)

    per_asset_results = run_parallel(
        tasks,
        worker=process_asset_through_s6,
        max_workers=config.runtime.workers,
        retry_policy=config.retry
    )
    checkpoint.save("asset_stage", per_asset_results)

    duplicate_groups = configure_deduper(config).build_groups(per_asset_results)
    checkpoint.save("dedup_stage", duplicate_groups)

    final_assets = run_parallel(
        per_asset_results,
        worker=lambda asset: evaluate_final_quality(asset, duplicate_groups, config)
    )
    checkpoint.save("quality_stage", final_assets)

    episode_results = check_episode_integrity(final_assets, config)
    gate = evaluate_batch_gate(final_assets, episode_results, config)

    if gate.status == "needs_confirmation":
        checkpoint.save("gate_stage", gate)
        return gate

    publish_atomically(final_assets, episode_results, gate)
    write_reports(final_assets, episode_results, gate)
    return gate
```

### 13.4 `process_asset_through_s6`

```python
def process_asset_through_s6(task, config, registry):
    asset = task.asset
    cleaner = registry.get_cleaner(asset.modality, config)

    try:
        probe = cleaner.probe(asset)
        normalized = cleaner.normalize(asset, probe)
        repaired = cleaner.repair(asset, normalized, config)
        metrics = cleaner.measure(repaired)
        fingerprint = registry.get_deduper(asset.modality).fingerprint(repaired)

        return PreliminaryResult(
            asset=asset,
            probe=probe,
            clean_uri=repaired.uri,
            fingerprint=fingerprint,
            metrics=metrics,
            status="fingerprinted"
        )
    except RetryableError as error:
        return retry_or_quarantine(task, error, config)
    except ValidationError as error:
        return quarantine(task, error, config)
```

---

## 14. 异常分类、重试与路由

### 14.1 错误码

| 错误码 | 类型 | 是否重试 | 默认状态 |
|---|---|---:|---|
| `E_FILE_NOT_FOUND` | 输入 | 否 | quarantine |
| `E_FILE_CHANGED` | 快照 | 是，重建快照 | needs_retry |
| `E_IO_TRANSIENT` | I/O | 是，指数退避 | retry |
| `E_DECODE` | 内容 | 否 | quarantine |
| `E_CODEC_MISSING` | 环境 | 否 | needs_confirmation |
| `E_IMAGE_RESOURCE_LIMIT` | 资源 | 否 | quarantine |
| `E_AUDIO_STREAM_MISSING` | 内容 | 否 | quarantine |
| `E_TEXT_ENCODING` | 内容 | 否 | quarantine |
| `E_TIME_NON_MONOTONIC` | 时间 | 否 | quarantine |
| `E_UNIT_MISSING` | Schema | 否 | needs_confirmation |
| `E_PHYSICAL_VIOLATION` | 安全 | 否 | manual_review |
| `E_DUPLICATE` | 去重 | 否 | quarantine/weak_label |
| `E_PRIVACY_BLOCK` | 合规 | 否 | manual_review |
| `E_OPERATOR_MISSING` | 环境 | 否 | needs_confirmation |

### 14.2 重试准则

仅以下错误自动重试：

- 临时文件读取失败。
- 子进程超时但重新探测可恢复。
- 本机队列或存储短暂不可用。

以下错误不得自动重试：

- 文件损坏。
- Schema 错误。
- 单位缺失。
- 物理边界违规。
- 隐私阻断。
- 不支持的编码。

默认重试一次，指数退避 1 秒和 2 秒；不得无限重试。

---

## 15. 可观测性与清洗报告

每个 stage event 至少包含：

```json
{
  "timestamp": "2026-10-26T12:00:00Z",
  "run_id": "run-20261026-001",
  "episode_id": "ep001",
  "asset_id": "ep001_image_001",
  "modality": "image",
  "stage": "normalize",
  "operator": "image_default_v1",
  "operator_version": "1.0.0",
  "config_hash": "sha256:...",
  "input_checksum": "sha256:...",
  "output_checksum": "sha256:...",
  "attempt": 1,
  "elapsed_ms": 18,
  "status": "completed",
  "error_code": null
}
```

清洗报告必须包含：

- 输入资产数、accepted 数、quarantine 数、drop 数和待确认数。
- 各模态处理成功率。
- 各步骤耗时。
- 各错误码次数。
- 重复组数量和近似重复数量。
- episode 完整性分布。
- 被修复资产数量和修复方式。
- 隐私处理次数。
- 清洗配置哈希和算子版本。
- 最终 manifest 路径和校验和。

---

## 16. 测试方案

### 16.1 单元测试

| 模块 | 测试内容 |
|---|---|
| image | EXIF 旋转、透明通道、损坏图像、超大图像、dHash 稳定性 |
| audio | 截断 WAV、单/双声道、静音、削波、DC 偏移、VAD 边界 |
| text | UTF-8/GB18030、BOM、CRLF、控制字符、替换字符、PII |
| sensor | 非单调时间戳、重复时间戳、NaN、单位缺失、物理越界、gap 检测 |
| manifest | schema 校验、重复 asset_id、路径越界、校验和验证 |
| gate | 失败率边界、确认触发、drop/quarantine 路由 |
| atomic_io | 中断后不产生半成品、manifest 最后提交 |

### 16.2 集成测试数据

至少准备 4 个 fixture episode：

1. 四模态完整且健康。
2. 图像损坏但其他模态健康。
3. 音频静音且文本编码异常。
4. 传感器时间戳非单调、单位缺失或物理越界。

### 16.3 验收标准

- 四类模态均能完成 S0–S11。
- 每个资产恰有一个最终状态。
- accepted 资产均有标准格式、QC 结果和校验和。
- 损坏和不可解码资产不会进入 accepted manifest。
- 重复资产不被物理删除，关系可双向查询。
- 传感器清洗不修改原始时间戳和原始数值。
- 相同 task_key 重跑产生 cache hit，不重复执行算子。
- 输出目录非空时拒绝覆盖。
- 失败率超阈值时停止发布并返回 `needs_confirmation`。
- 清洗报告能够定位到具体 episode、资产、算子、参数和错误码。
- 健康 fixture 的成功率为 100%，损坏 fixture 均按预期隔离。

---

## 17. 开发任务拆解

以下工期为建议值，可由 2–3 名工程师并行。

| 任务 | 预计工期 | 负责人角色 | 交付物 |
|---|---:|---|---|
| 数据契约、配置和状态机 | 2 天 | 数据平台工程师 | `contracts.py`、配置 schema、状态转换测试 |
| 快照、manifest 和幂等机制 | 2 天 | 数据平台工程师 | 快照清单、task_key、缓存命中测试 |
| 图像清洗算子 | 3 天 | CV 工程师 | 规范化、dHash、QC 和图像测试集 |
| 语音清洗算子 | 3 天 | 音频工程师 | WAV 规范化、VAD、音频指标和测试集 |
| 文本清洗算子 | 2 天 | NLP 工程师 | 编码、Unicode、PII 和质量检查 |
| 传感器清洗算子 | 3 天 | 机器人数据工程师 | schema profile、时间与物理校验、Parquet 输出 |
| 去重框架 | 2 天 | 数据平台工程师 | 精确和近重复接口、重复组和血缘 |
| 跨模态完整性检查 | 2 天 | 多模态工程师 | episode 完整性摘要、缺失策略 |
| 编排器、门控和报告 | 3 天 | 数据平台工程师 | S0–S11 编排、checkpoint、JSON/Markdown 报告 |
| 集成测试与故障注入 | 3 天 | QA/开发工程师 | fixture、故障测试和验收报告 |

总工作量约 25 人日，建议排期 4–5 周。

---

## 18. Definition of Done

P3 清洗阶段只有在以下条件全部满足时才算完成：

1. 四类模态均有独立算子、配置和测试。
2. 原始资产不被修改或删除。
3. S0–S11 可从配置启动，并能断点续跑。
4. accepted 资产均具备规范格式、QC、血缘和 SHA-256。
5. 所有失败均可映射到错误码和明确状态。
6. 数据集级去重、episode 完整性检查和批次门控均已实现。
7. 隐私策略和审计日志可配置。
8. JSON 和 Markdown 报告均可生成。
9. 集成测试覆盖健康、损坏、重复、缺失和人工确认场景。
10. 开发人员无需查看其他文档即可按接口和配置完成新增模态扩展。
