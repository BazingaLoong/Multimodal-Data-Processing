# P3 多模态数据清洗独立开发手册

## 0. 文档使用说明

本手册是 P3 数据清洗阶段的独立开发依据。开发人员只需要本手册、输入的原始数据和本机运行环境，即可完成设计、编码、测试和验收，不需要再次确认清洗边界、处理顺序、默认参数或文件格式。

本手册固定以下基本决策：

| 决策 | 已固定方案 |
|---|---|
| P3 范围 | 只做数据清洗，不做标准化、语义标注、融合对齐和模型训练 |
| 支持模态 | 图像、语音、文本、传感器时序数据 |
| 原始数据策略 | 只读，不覆盖、不移动、不物理删除 |
| 清洗产物 | 生成新的派生资产和结构化清单 |
| 时间单位 | 纳秒整数，统一 UTC epoch 或明确的设备时钟域 |
| 默认处理方式 | 可确定修复的自动修复；不可修复的隔离；无法判定的转人工复核 |
| 默认失败策略 | `quarantine` |
| 默认是否保留重复原始资产 | 保留 |
| 默认是否插值 | 否 |
| 默认是否做语义改写 | 否 |
| 默认配置格式 | UTF-8 JSON |
| 默认运行模式 | 单机、文件系统、CPU 可运行；音频解码可调用本机 FFmpeg |
| 默认编程环境 | Python 3.11、NumPy、Pillow、PyArrow |

### 0.1 固定依赖清单

| 依赖 | 版本建议 | 用途 |
|---|---|---|
| Python | 3.11.x | 运行时 |
| Pillow | >=10,<13 | 图像结构验证、完整解码和 dHash 输入 |
| NumPy | >=1.24,<3 | 数值处理、传感器列计算 |
| PyArrow | >=15,<20 | Parquet 读取和写入 |
| FFmpeg/ffprobe | 6.1 或以上 | 音频流探测与 PCM 解码 |
| pytest | >=8,<10 | 开发期测试 |

MIME 检测必须基于文件魔数和已解码结构，不得仅信任扩展名。

本手册中的“清洗”只解决数据本身的可识别问题。以下内容明确不属于 P3：

- 图像缩放、裁剪、颜色空间转换、模型预处理。
- 音频降采样、降噪、ASR、VAD 语义分段。
- 文本分词、摘要、纠错、同义改写、意图抽取。
- 传感器插值、重采样、动作阶段识别。
- 隐私脱敏、访问控制和合规审批。
- 跨模态时间对齐、空间对齐、数据融合。
- 自动标注和训练数据难例筛选。

结构校验、内容可解码性、去重、非法字符和非法时间戳属于清洗；清晰度、信噪比、模型置信度和业务价值评分属于质检。

---

## 1. P3 清洗的准确定义

### 1.1 定义

数据清洗是：针对原始数据中可识别、可判定、可记录的质量缺陷，按照固定规则执行检测、最小修复、去重、隔离或人工复核，并输出可验证的清洗派生资产和血缘信息。

### 1.2 清洗目标

1. 排除无法解析或内容不完整的数据。
2. 修复编码、字符、空值、重复时间戳和重复样本等明确问题。
3. 识别多模态 episode 的 manifest 和字段级冲突。
4. 保留所有原始证据和清洗决策。
5. 确保下游只读取状态明确的清洗资产。
6. 确保同一输入、配置和算子版本可重复得到相同结果。

### 1.3 不属于清洗的工作

| 工作 | 所属阶段 | 为什么不属于清洗 |
|---|---|---|
| RGB 转换、图像 resize | 标准化/模型预处理 | 改变表示形式或模型输入 |
| EXIF 方向校正后的图像输出 | 标准化 | 语义不变但属于统一表示 |
| 图像模糊阈值判断 | 质检 | 判断质量高低，不是数据结构错误 |
| 音频重采样、降噪 | 音频预处理 | 改变采样和信号表示 |
| VAD 切片 | 音频特征/标注 | 产生语音区间语义 |
| ASR 转写 | 标注 | 生成新的文本语义 |
| 文本同义词替换 | 改写/增强 | 改变语义 |
| PII 删除或掩码 | 隐私治理 | 合规转换，不是质量问题 |
| 传感器插值、重采样 | 对齐 | 改变原始观测并生成目标时间轴 |
| 动作事件分段 | 标注 | 生成动作语义 |
| 模态时间对齐 | 融合 | 组合跨模态数据 |

### 1.4 严格原则

1. **原始不可变**：原始文件只读，清洗写入新目录。
2. **问题驱动**：没有检测到问题，不生成无必要的派生内容。
3. **最小修复**：只修复规则明确、可复现的问题。
4. **不猜测语义**：模型不能用于猜测缺失单位、缺失时间戳或改写文本。
5. **失败关闭**：无法可靠判断时不能状态为 accepted。
6. **全量记录**：每个资产记录原始校验和、清洗校验和、算子版本、配置哈希和错误码。
7. **确定性**：排序、哈希、编码和规则执行不得依赖文件遍历偶然顺序。
8. **原子发布**：下游不能读取到半成品清洗目录。

---

## 2. P3 输入与输出

### 2.1 输入方式

推荐输入为只读数据目录：

```text
raw/
  episode_001/
    image/
      front.png
    audio/
      instruction.wav
    text/
      instruction.txt
    sensor_series/
      joints.csv
  episode_002/
    ...
```

如果输入是该目录，P3 按以下规则生成资产清单：

1. episode 是 `episode_*` 目录的直接上级名称。
2. 一级子目录名必须是 `image`、`audio`、`text`、`sensor_series`。
3. 二级文件是该模态资产。
4. 文件名不含实现要求时，`asset_id` 由相对路径生成。
5. 隐藏目录、临时文件和输出目录不会被扫描。

也可以提供 `input_manifest.jsonl`，每行一个资产：

```json
{"asset_id":"ep001_image_front","episode_id":"ep001","modality":"image","source_uri":"episode_001/image/front.png"}
{"asset_id":"ep001_audio_instruction","episode_id":"ep001","modality":"audio","source_uri":"episode_001/audio/instruction.wav"}
{"asset_id":"ep001_text_instruction","episode_id":"ep001","modality":"text","source_uri":"episode_001/text/instruction.txt"}
{"asset_id":"ep001_sensor_joints","episode_id":"ep001","modality":"sensor_series","source_uri":"episode_001/sensor_series/joints.csv"}
```

### 2.2 支持的原始格式

| 模态 | 支持格式 | 必需元数据 |
|---|---|---|
| image | PNG、JPEG、BMP、TIFF、WebP | `image_id` 可选；文件必须可完整解码 |
| audio | WAV、FLAC；MP4/MKV 中音频轨 | 采样时间戳可选但建议提供 |
| text | UTF-8、UTF-8 BOM、GB18030 | episode 级指令必须属于有效 episode |
| sensor_series | CSV、JSONL、Parquet；NPY 可选 | 时间戳字段、列单位、采样率或期望周期 |

### 2.3 输出目录

```text
runs/<run_id>/
  input_snapshot.jsonl
  plan.json
  clean/
    accepted/
      manifest.jsonl
      assets/<asset_id>/<content>
    quarantine/
      manifest.jsonl
    review/
      manifest.jsonl
    episode_manifest.jsonl
  logs/events.jsonl
  reports/cleaning_report.json
  reports/cleaning_report.md
  state/checkpoint.json
```

`accepted`、`quarantine` 和 `review` 三个目录必须全部存在，即使为空。

### 2.4 输出文件约定

| 模态 | accepted 内容 | 说明 |
|---|---|---|
| image | 原始编码文件复制或修正后的副本 | 不清洗为训练图像格式 |
| audio | 原始音频容器复制或修复后的音频文件 | 不重采样、不降噪 |
| text | UTF-8 文本副本 | 去除 BOM 和非法控制字符后的派生文本 |
| sensor_series | Parquet | 删除非法行、标记无效字段后的清洗时序表 |

所有 accepted 资产必须有 `clean_uri`、`clean_checksum`、`qc`、`issues` 和 `lineage`。

---

## 3. 数据结构定义

### 3.1 RawAsset

```json
{
  "schema_version": "p3-raw-v1",
  "asset_id": "ep001_image_front",
  "episode_id": "ep001",
  "modality": "image",
  "source_uri": "/data/raw/episode_001/image/front.png",
  "source_checksum": "sha256:...",
  "timestamp_start_ns": 1730000000000000000,
  "timestamp_end_ns": 1730000000033333333,
  "episode_profile": "default",
  "metadata": {
    "device_id": "front_camera",
    "clock_domain": "ptp",
    "calibration_version": "calib-v1"
  }
}
```

字段规则：

- `asset_id`：全局唯一，只允许字母、数字、下划线、短横线和点。
- `episode_id`：全局唯一，必填。
- `modality`：只能是 `image`、`audio`、`text`、`sensor_series`。
- `source_uri`：绝对路径或相对于 `input_root` 的路径；解析后必须是输入根目录内的普通文件，不允许目录越界。
- `source_checksum`：不存在时在 C02 计算并补全。
- 时间戳允许为空，但下游时间相关能力必须通过 `timebase_status=missing` 得知。
- `sensor_series` 资产必须在 `metadata.profile_id` 中引用配置里的 sensor profile。
- `episode_profile` 可省略；省略时使用 `episode_profiles.default`。

### 3.2 CleanAsset

```json
{
  "schema_version": "p3-clean-v1",
  "asset_id": "ep001_image_front",
  "episode_id": "ep001",
  "modality": "image",
  "status": "accepted",
  "source_uri": "/data/raw/episode_001/image/front.png",
  "source_checksum": "sha256:...",
  "clean_uri": "clean/accepted/assets/ep001_image_front/front.png",
  "clean_checksum": "sha256:...",
  "issues": [],
  "repairs": [],
  "duplicate_of": null,
  "duplicate_group_id": null,
  "qc": {
    "passed": true,
    "checks": {
      "file_exists": true,
      "checksum_matches": true,
      "format_decodes": true,
      "schema_valid": true
    },
    "metrics": {
      "size_bytes": 18233,
      "decoded": true
    },
    "failures": []
  },
  "lineage": {
    "cleaner_version": "p3-clean-v1.0.0",
    "config_hash": "sha256:...",
    "task_key": "sha256:...",
    "attempts": 1
  }
}
```

### 3.3 Issue

```json
{
  "code": "TEXT_INVALID_CONTROL_CHAR",
  "severity": "repairable",
  "message": "发现 3 个 NUL 控制字符",
  "location": "offset=120,offset=450,offset=980",
  "action": "removed",
  "rule_version": "text-clean-v1"
}
```

严重级别：

| 级别 | 含义 | 默认路由 |
|---|---|---|
| `fatal` | 无法解析或数据不完整 | quarantine |
| `repairable` | 规则明确可自动修复 | 修复后继续验证 |
| `reviewable` | 规则无法安全判断 | review |
| `warning` | 不影响清洗结论 | accepted |
| `duplicate` | 有效但重复 | quarantine 或 weak-data |

### 3.4 状态机

```text
queued
→ validating
→ detected
→ repairing
→ post_validating
→ accepted | quarantined | manual_review | dropped
```

规则：

- `accepted` 必须通过全部硬性检查。
- `quarantined` 必须有至少一个 fatal 或 duplicate issue。
- `manual_review` 必须有至少一个 reviewable issue。
- `dropped` 只在显式配置 `on_error=drop` 时允许。
- 任何状态不能在原记录上回退；重跑生成新 `task_key` 记录。

---

## 4. 总体执行顺序

### 4.1 固定顺序

| 顺序 | 编号 | 步骤 | 输入 | 输出 |
|---:|---|---|---|---|
| 1 | C00 | 加载配置并预检 | 配置文件、算子注册表 | `plan.json` |
| 2 | C01 | 冻结输入快照 | 原始目录或输入 manifest | `input_snapshot.jsonl` |
| 3 | C02 | 资产盘点与幂等检查 | 快照 | 任务队列、缓存命中列表 |
| 4 | C03 | 源完整性检查 | RawAsset | 存在性、大小、校验和、MIME |
| 5 | C04 | 结构验证 | 源文件 | 解码、schema、时间列、声道等 |
| 6 | C05 | 问题检测 | 结构结果 | `Issue[]` |
| 7 | C06 | 执行最小修复 | `Issue[]` | 修复版派生文件、`repairs[]` |
| 8 | C07 | 内容指纹 | 修复后资产 | SHA-256、dHash、文本哈希、传感器摘要 |
| 9 | C08 | 数据集级去重 | 全批指纹 | 重复组、`duplicate_of` |
| 10 | C09 | 清洗后复检 | 派生文件 | 最终 QC |
| 11 | C10 | 状态路由 | 最终 QC、issue | accepted/quarantine/review |
| 12 | C11 | 原子发布与报告 | 路由结果 | manifest、报告、血缘 |

### 4.2 为什么不能调整顺序

| 顺序约束 | 原因 |
|---|---|
| 快照必须早于处理 | 防止数据在处理中途发生变化 |
| 完整性校验必须早于解码 | 不浪费时间处理缺失或校验失败文件 |
| 解码必须早于问题检测 | 需要真实格式、行数、采样率和字段信息 |
| 修复必须早于指纹 | 指纹要基于最终内容，不能基于中间状态 |
| 指纹必须早于去重 | 去重需要稳定的内容标识 |
| 去重必须早于最终路由 | 重复关系影响最终 accepted 判定 |
| 复检必须晚于修复 | 证明修复有效且未引入新问题 |
| 发布必须最后执行 | 避免下游读取半成品 |

### 4.3 批内执行模型

```text
阶段 A：C00–C02，单进程执行
阶段 B：C03–C07，按资产并行
阶段 C：C08，单进程执行全局去重
阶段 D：C09–C10，按资产并行
阶段 E：C11，单进程原子发布
```

唯一允许的并行是在阶段 B 和阶段 D 内。不得并行写同一个 `asset_id` 的目录。

---

## 5. 通用步骤实现规格

### 5.1 C00 配置和预检

实现步骤：

1. 加载 JSON 配置。
2. 校验未知字段。未知字段直接报配置错误，不允许静默忽略。
3. 校验数值范围、枚举值、路径和互斥选项。
4. 将路径解析为绝对路径，并验证输入目录只读、输出目录非空时拒绝启动。
5. 检查所有必需算子和依赖：Pillow、NumPy、FFmpeg/ffprobe、PyArrow。
6. 生成规范化配置 JSON 和 `config_hash`。
7. 写 `plan.json`，其中列出 modality、operator、processor_count 和预计输出路径。

### 5.2 C01 冻结输入快照

实现步骤：

1. 递归扫描输入目录，跳过隐藏文件和临时文件。
2. 使用 `realpath` 检查每个文件未越出输入根目录。
3. 按 `episode_id, modality, asset_id, source_uri` 排序。
4. 计算 SHA-256、文件大小、修改时间和真实 MIME。
5. 写 `input_snapshot.jsonl`，最后写完成标记。

拒绝情形：同一 `asset_id` 出现两次；同一路径对应两个模态；扫描过程中源文件大小或校验和变化。

### 5.3 C02 资产盘点与幂等

```text
asset_key = sha256(source_checksum + "|" + asset_id + "|" + episode_id)
task_key = sha256(asset_key + "|" + config_hash + "|" + operator_version)
```

若 `task_key` 已完成：

1. 验证输出文件存在且 `clean_checksum` 一致。
2. 验证 manifest 记录版本一致。
3. 标记 `cache_hit`。
4. 不重新执行清洗。

若输出存在但校验和不一致，写入新版本目录，原目录不改。

### 5.4 C03 源完整性

必须检查：

| 检查 | 通过条件 | 失败码 |
|---|---|---|
| 路径存在 | 是普通文件 | `FILE_NOT_FOUND` |
| 路径安全 | 位于输入根目录 | `PATH_OUT_OF_ROOT` |
| 文件非空 | size > 0 | `FILE_EMPTY` |
| 校验和 | 与快照一致 | `CHECKSUM_MISMATCH` |
| MIME | 属于该模态允许列表 | `MIME_NOT_ALLOWED` |

### 5.5 C04 结构验证

结构验证只判断可解析性，不判断业务质量。

| 模态 | 必查项 |
|---|---|
| image | 容器可打开、像素可完整读取、宽高为正整数、宽×高不超过限制 |
| audio | 音频容器可读、至少一个音频流、采样率为正、采样数大于零 |
| text | 编码可判定、可完整解码、字符总数不超过限制 |
| sensor_series | 文件可读取、必需列存在、时间列可转为整数、单位元数据存在 |

### 5.6 C05 问题检测

检测规则必须按模态插件执行，并统一输出 `Issue`。规则顺序不影响结果，但输出排序固定为 `severity, code, location`。

### 5.7 C06 最小修复

规则：

- 仅执行 `repairable` issue 对应的固定修复函数。
- 每个修复函数必须有独立版本号。
- 修复后必须形成新文件或明确标记 `no_content_change`。
- 修复失败时将原 issue 升级为 fatal。
- 不允许同一 issue 自动重试超过一次。

### 5.8 C07 内容指纹

| 模态 | 指纹 |
|---|---|
| image | SHA-256 + dHash |
| audio | SHA-256；v1 不计算近重复声学指纹 |
| text | UTF-8 normalized text 的 SHA-256 |
| sensor_series | 原始内容 SHA-256 + schema hash |

### 5.9 C08 数据集级去重

执行顺序：

1. 先按 SHA-256 分组完全重复资产。
2. 图像再按 dHash 汉明距离比较近重复。
3. 文本按 64 位 SimHash 比较近重复。
4. 音频 v1 只使用 SHA-256；`audio_fingerprint` 只能为 false。
5. 传感器只使用内容 SHA-256 和 schema hash 组合。
6. 同组按 `episode_id`、`asset_id` 升序保留第一个为 canonical。
7. 其他资产标记 `duplicate_of=canonical_id`。

### 5.10 C09 清洗后复检

复检项：

- 文件存在且非空。
- 格式可解码或 schema 可读取。
- 修复后必需字段仍存在。
- 行数减少量不超过配置上限。
- 文本没有残留控制字符。
- 传感器时间戳仍单调。
- `clean_checksum` 与写入文件一致。

### 5.11 C10 状态路由

路由优先级：

```text
fatal issue > reviewable issue > duplicate > accepted
```

`drop` 只在配置允许且资产属于 pure duplicate 或 fatal decoding error 时使用。

### 5.12 C11 原子发布

1. 写入 `clean/.staging-<run_id>`。
2. 完成所有 manifest 和资产写入。
3. 逐行校验 manifest 的路径和 SHA-256。
4. 校验 accepted、quarantine、review 资产数量与 manifest 一致。
5. 写 `episode_manifest.jsonl` 并校验 episode 计数。
6. 写 `COMPLETE` 标记。
7. 使用原子 rename 改为 `clean`。
8. 写 JSON/Markdown 报告。

---

## 6. 图像数据清洗规格

### 6.1 图像问题清单

| 问题码 | 检测方法 | 级别 | 清洗动作 |
|---|---|---|---|
| `IMAGE_DECODE_FAILURE` | 完整读取像素失败 | fatal | quarantine |
| `IMAGE_ZERO_DIMENSION` | width 或 height ≤0 | fatal | quarantine |
| `IMAGE_RESOURCE_LIMIT` | width×height 超上限 | fatal | quarantine |
| `IMAGE_TRUNCATED` | 声明尺寸与实际解码行不符 | fatal | quarantine |
| `IMAGE_MIME_MISMATCH` | MIME 不在允许列表 | reviewable | review |
| `IMAGE_EXIF_ORIENTATION_PRESENT` | EXIF orientation 非 1 | warning | accepted，交标准化阶段处理 |
| `IMAGE_DUPLICATE_EXACT` | SHA-256 相同 | duplicate | 标记重复 |
| `IMAGE_DUPLICATE_NEAR` | dHash 距离 ≤阈值 | duplicate | 标记重复 |

### 6.2 默认参数

| 参数 | 默认值 | 可调范围 |
|---|---:|---:|
| `max_pixels` | 100,000,000 | 1e6–1e9 |
| `dhash_size` | 8 | 8–16 |
| `near_duplicate_distance` | 2 | 0–8 |
| `copy_valid_source` | true | true/false |

### 6.3 实现步骤

```python
def clean_image(asset, config):
    check_file_exists(asset)
    mime = detect_mime(asset.source_uri)
    require(mime in config.image.allowed_mimes, "IMAGE_MIME_MISMATCH", "reviewable")

    with Image.open(asset.source_uri) as image:
        width, height = image.size
        require(width > 0 and height > 0, "IMAGE_ZERO_DIMENSION", "fatal")
        require(width * height <= config.image.max_pixels, "IMAGE_RESOURCE_LIMIT", "fatal")
        image.load()
        orientation = image.getexif().get(274, 1)
        fingerprint_image = apply_exif_orientation(image)
        dhash_value = dhash(fingerprint_image, config.image.dhash_size)

    output = copy_or_derive_image(asset, config.image)
    return CleanImage(
        output=output,
        dhash=dhash_value,
        orientation_present=(orientation != 1)
    )
```

### 6.4 禁止事项

- 不得在 P3 中缩放、裁剪或转为训练尺寸。
- 不得因模糊、太暗或构图不佳直接清洗。
- 不得对损坏 JPEG 无限尝试修复。
- 不得删除原始图像。

---

## 7. 语音数据清洗规格

### 7.1 语音问题清单

| 问题码 | 检测方法 | 级别 | 清洗动作 |
|---|---|---|---|
| `AUDIO_DECODE_FAILURE` | 音频无法解码 | fatal | quarantine |
| `AUDIO_STREAM_MISSING` | 容器无音频流 | fatal | quarantine |
| `AUDIO_ZERO_SAMPLES` | 采样数为 0 | fatal | quarantine |
| `AUDIO_INVALID_SAMPLE_RATE` | 采样率 ≤0 | fatal | quarantine |
| `AUDIO_TIMESTAMP_MISSING` | 容器无可用采集时间 | reviewable | review |
| `AUDIO_TIMESTAMP_NON_MONOTONIC` | segment 时间倒序 | fatal | quarantine |
| `AUDIO_DUPLICATE_EXACT` | SHA-256 相同 | duplicate | 标记重复 |

注意：削波、全静音、信噪比、VAD 区间和转写属于质检或标注，不进入 P3。

### 7.2 默认参数

| 参数 | 默认值 | 可调范围 |
|---|---:|---:|
| `max_duration_sec` | 3600 | 60–86400 |
| `copy_valid_source` | true | true/false |

### 7.3 实现步骤

```python
def clean_audio(asset, config):
    probe = ffprobe(asset.source_uri)
    require(probe.has_audio, "AUDIO_STREAM_MISSING", "fatal")
    require(probe.sample_rate > 0, "AUDIO_INVALID_SAMPLE_RATE", "fatal")

    samples, sample_rate = decode_audio_float32(asset.source_uri)
    require(len(samples) > 0, "AUDIO_ZERO_SAMPLES", "fatal")
    require(
        len(samples) / sample_rate <= config.audio.max_duration_sec,
        "AUDIO_TOO_LONG",
        "fatal"
    )

    output = copy_audio_source(asset, config.audio)
    return CleanAudio(output=output, sample_rate=sample_rate)
```

### 7.4 禁止事项

- 不重采样。
- 不降噪。
- 不切掉静音段。
- 不做 VAD 或 ASR。
- 不以削波、全静音或“噪声大”直接判定数据损坏。

---

## 8. 文本数据清洗规格

### 8.1 文本问题清单

| 问题码 | 检测方法 | 级别 | 清洗动作 |
|---|---|---|---|
| `TEXT_EMPTY` | 清理后为 0 字符 | fatal | quarantine |
| `TEXT_ENCODING_UNKNOWN` | 所有配置编码解码失败 | fatal | quarantine |
| `TEXT_ENCODING_FALLBACK` | UTF-8 失败但 GB18030 成功 | repairable | 写 UTF-8 副本 |
| `TEXT_BOM_PRESENT` | 文件头包含 BOM | repairable | 移除 BOM |
| `TEXT_INVALID_CONTROL_CHAR` | 包含 NUL 等禁止控制字符 | repairable | 删除并记录位置 |
| `TEXT_REPLACEMENT_CHAR` | 包含 U+FFFD | reviewable | review |
| `TEXT_DUPLICATE_EXACT` | 规范化文本 SHA-256 相同 | duplicate | 标记重复 |
| `TEXT_DUPLICATE_NEAR` | SimHash 相似度超阈值 | warning/duplicate | 默认 warning |

### 8.2 默认参数

| 参数 | 默认值 | 可调范围 |
|---|---:|---:|
| `encodings` | `utf-8-sig,utf-8,gb18030` | 有顺序的编码列表 |
| `max_chars` | 1,000,000 | 1,000–10,000,000 |
| `remove_control_chars` | true | true/false |
| `normalize_line_endings` | false | true/false |
| `collapse_whitespace` | false | true/false |
| `near_duplicate_threshold` | 0.90 | 0.80–0.99 |

### 8.3 实现步骤

```python
def clean_text(asset, config):
    raw = read_bytes(asset.source_uri)
    decoded = None
    selected_encoding = None
    for encoding in config.text.encodings:
        try:
            decoded = raw.decode(encoding)
            selected_encoding = encoding
            break
        except UnicodeDecodeError:
            continue
    require(decoded is not None, "TEXT_ENCODING_UNKNOWN", "fatal")

    text = decoded.lstrip("\ufeff")
    text = remove_forbidden_controls(text, keep={"\n", "\t"})
    if config.text.normalize_line_endings:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    if config.text.collapse_whitespace:
        text = collapse_consecutive_spaces(text)
    require(len(text) <= config.text.max_chars, "TEXT_TOO_LONG", "fatal")
    require(len(text) > 0, "TEXT_EMPTY", "fatal")

    output = write_utf8_text(asset, text, config.text)
    return CleanText(output=output, normalized_text=text)
```

### 8.4 禁止事项

- 不使用 LLM 纠正错别字。
- 不删除敏感信息；隐私处理是独立阶段。
- 不将缺失标点自动补全。
- 不把相近文本物理删除，只标记重复或警告。

---

## 9. 传感器时序数据清洗规格

### 9.1 必需输入 schema

默认必需字段：

```text
timestamp_ns  int64
```

检测 profile 必须定义：

```json
{
  "profile_id": "joint_v1",
  "required_columns": ["timestamp_ns", "joint_position"],
  "optional_columns": ["joint_velocity", "joint_effort", "valid_mask"],
  "units": {
    "timestamp_ns": "ns",
    "joint_position": "rad",
    "joint_velocity": "rad/s",
    "joint_effort": "Nm"
  },
  "expected_rate_hz": 50,
  "max_gap_factor": 2.0,
  "physical_limits": {
    "joint_position": [-3.2, 3.2],
    "joint_velocity": [-5.0, 5.0],
    "joint_effort": [-100.0, 100.0]
  }
}
```

### 9.2 传感器问题清单

| 问题码 | 检测方法 | 级别 | 清洗动作 |
|---|---|---|---|
| `SENSOR_REQUIRED_COLUMN_MISSING` | 必需列不存在 | fatal | quarantine |
| `SENSOR_UNIT_MISSING` | profile 要求单位但文件/清单缺失 | reviewable | review |
| `SENSOR_TIMESTAMP_NON_MONOTONIC` | 任一相邻时间戳下降 | fatal | quarantine |
| `SENSOR_TIMESTAMP_DUPLICATE_IDENTICAL` | 时间戳重复且整行相同 | repairable | 保留首个 |
| `SENSOR_TIMESTAMP_DUPLICATE_CONFLICT` | 时间戳重复但值不同 | reviewable | review |
| `SENSOR_NONFINITE_REQUIRED` | 必需字段 NaN/Inf | fatal | quarantine |
| `SENSOR_NONFINITE_OPTIONAL` | 可选字段 NaN/Inf | repairable | 置空并写 mask |
| `SENSOR_PHYSICAL_LIMIT` | 超 profile 边界 | reviewable | review |
| `SENSOR_GAP` | 间隔 > 期望周期×factor | warning | accepted，保留 gap 标记 |
| `SENSOR_DUPLICATE_EXACT` | 文件 SHA-256 相同 | duplicate | 标记重复 |

### 9.3 默认参数

| 参数 | 默认值 | 可调范围 |
|---|---:|---:|
| `max_rows` | 5,000,000 | 10k–50M |
| `max_gap_factor` | 2.0 | 1.1–10.0 |
| `drop_identical_duplicate_rows` | true | true/false |
| `set_optional_nonfinite_to_null` | true | true/false |
| `silent_interpolation` | false | 固定 false |

### 9.4 实现步骤

```python
def clean_sensor_series(asset, config):
    frame = read_table(asset.source_uri)
    profile = load_sensor_profile(asset.metadata.profile_id, config)

    validate_required_columns(frame, profile.required_columns)
    validate_units(frame, profile.units)
    require(len(frame) <= config.sensor.max_rows, "SENSOR_TOO_MANY_ROWS", "fatal")
    require(is_monotonic(frame["timestamp_ns"]), "SENSOR_TIMESTAMP_NON_MONOTONIC", "fatal")

    frame = remove_identical_duplicate_timestamps(frame)
    conflicting = find_duplicate_timestamp_conflicts(frame)
    if conflicting:
        add_issue("SENSOR_TIMESTAMP_DUPLICATE_CONFLICT", "reviewable")

    required_nonfinite = find_nonfinite(frame, profile.required_columns)
    require(not required_nonfinite, "SENSOR_NONFINITE_REQUIRED", "fatal")

    for column in profile.optional_columns:
        frame[f"{column}_valid"] = frame[column].notna()
        frame.loc[~np.isfinite(frame[column]), column] = None

    violations = detect_physical_violations(frame, profile.physical_limits)
    if violations:
        add_issue("SENSOR_PHYSICAL_LIMIT", "reviewable")

    frame = mark_gaps(frame, profile.expected_rate_hz, config.sensor.max_gap_factor)
    output = write_clean_parquet(frame, asset, config.sensor)
    return CleanSensor(output=output, profile=profile)
```

### 9.5 禁止事项

- 不重采样。
- 不插值。
- 不裁剪物理越界值。
- 不猜单位。
- 不根据动作结果删除“失败 episode”。

### 9.6 Sensor profile 选择规则

1. 从 `asset.metadata.profile_id` 读取 profile 名称。
2. profile 必须存在于配置 `sensor_series.profiles`。
3. profile 不存在时产生 `SENSOR_PROFILE_MISSING`，状态为 review。
4. 同一资产只能使用一个 profile，不允许运行时自动猜测。

---

## 10. 多模态清洗关系

P3 对多模态的“关系清洗”仅包括 manifest 一致性，不包括融合。

### 10.1 Episode 检查

| 检查 | 失败码 | 路由 |
|---|---|---|
| episode_id 为空 | `EPISODE_ID_MISSING` | review |
| asset_id 在 episode 内重复 | `ASSET_ID_DUPLICATE` | review |
| 模态值非法 | `MODALITY_INVALID` | quarantine |
| 同一 episode 的 clock domain 冲突 | `CLOCK_DOMAIN_CONFLICT` | review |
| 同一 episode 的 robot_id 冲突 | `ROBOT_ID_CONFLICT` | review |
| 同一 episode 的标定版本冲突 | `CALIBRATION_VERSION_CONFLICT` | review |
| source path 指向目录外 | `PATH_OUT_OF_ROOT` | quarantine |

### 10.2 不执行的检查

- 不检查音视频帧级偏差。
- 不检查文本是否覆盖动作时间段。
- 不对图像和传感器建立目标时间轴。
- 不生成融合样本。

这些工作必须在 P4 对齐全流程中完成。

### 10.3 Episode profile 与完整性路由

配置中的 `episode_profiles` 决定每类 episode 的必需模态：

```json
{
  "episode_profiles": {
    "default": {
      "required": ["image", "text", "sensor_series"],
      "optional": ["audio"]
    }
  }
}
```

每个 episode 使用 `episode_profile` 字段选择 profile；字段缺失时使用 `default`。

Episode 状态规则：

| 条件 | episode_status |
|---|---|
| 所有 required 模态至少有一个 accepted 资产 | accepted |
| required 模态存在，但某个 required 模态只有 quarantine/review | partial |
| required 模态完全缺失 | review |
| manifest ID、robot_id、clock_domain 或标定版本冲突 | review |

`episode_manifest.jsonl` 每行输出：

```json
{
  "episode_id": "ep001",
  "episode_profile": "default",
  "status": "accepted",
  "required_modalities": ["image", "text", "sensor_series"],
  "accepted_assets_by_modality": {"image": 1, "text": 1, "sensor_series": 1, "audio": 1},
  "missing_required_modalities": [],
  "issues": []
}
```

Episode 层不删除资产；资产本身仍保留各自状态。它只提供下游过滤依据。

---

## 11. 去重规则

### 11.1 完全重复

```text
key = sha256(file_bytes)
```

完全重复默认标记为 quarantine，不删除原始文件。

### 11.2 图像近重复

1. 在内存中按 EXIF 方向校正。
2. 转灰度。
3. resize 为 `(dhash_size+1, dhash_size)`。
4. 比较相邻像素生成 dHash。
5. 汉明距离 ≤ `near_duplicate_distance` 判为近重复。
6. 默认保留 `episode_id + asset_id` 字典序第一个。

### 11.3 文本近重复

算法固定为：

1. 将清洗后的文本转小写，仅保留所有非空白字符。
2. 生成字符 3-gram；不足 3 字符时使用完整字符串作为一个 shingle。
3. 每个 shingle 使用 BLAKE2b、`digest_size=8` 得到 64 位哈希。
4. 对 64 个 bit 位置统计 0 和 1 票数，多数票生成 64 位 SimHash。
5. 相似度定义为 `1 - hamming_distance / 64`。
6. 相似度 ≥ `near_duplicate_threshold` 时产生 `TEXT_DUPLICATE_NEAR`。

默认只产生警告，不将资产移入重复状态。配置 `text_near_duplicate_action=quarantine` 时才路由到 quarantine。

### 11.4 重复关系字段

```json
{
  "duplicate_group_id": "duplicate-000001",
  "duplicate_of": "ep001_image_front",
  "duplicate_kind": "near_image",
  "distance": 1
}
```

---

## 12. 配置规范

### 12.1 完整配置模板

```json
{
  "schema_version": "p3-config-v1",
  "input_root": "/data/raw",
  "output_root": "/data/runs/p3-run-001",
  "mode": "clean",
  "on_error": "quarantine",
  "retry_count": 1,
  "workers": 4,
  "batch": {
    "max_asset_failure_rate": 0.20,
    "max_episode_failure_rate": 0.15,
    "pause_on_review_ratio": 0.10
  },
  "episode_profiles": {
    "default": {
      "required": ["image", "text", "sensor_series"],
      "optional": ["audio"]
    }
  },
  "image": {
    "allowed_mimes": ["image/png", "image/jpeg", "image/bmp", "image/tiff", "image/webp"],
    "max_pixels": 100000000,
    "dhash_size": 8,
    "near_duplicate_distance": 2,
    "copy_valid_source": true
  },
  "audio": {
    "allowed_mimes": ["audio/wav", "audio/flac", "audio/mp4", "video/mp4", "video/x-matroska"],
    "max_duration_sec": 3600,
    "copy_valid_source": true
  },
  "text": {
    "encodings": ["utf-8-sig", "utf-8", "gb18030"],
    "max_chars": 1000000,
    "remove_control_chars": true,
    "normalize_line_endings": false,
    "collapse_whitespace": false,
    "near_duplicate_threshold": 0.90,
    "text_near_duplicate_action": "warning"
  },
  "sensor_series": {
    "formats": ["csv", "jsonl", "parquet", "npy"],
    "max_rows": 5000000,
    "max_gap_factor": 2.0,
    "drop_identical_duplicate_rows": true,
    "set_optional_nonfinite_to_null": true,
    "silent_interpolation": false,
    "profiles": {
      "joint_v1": {
        "required_columns": ["timestamp_ns", "joint_position"],
        "optional_columns": ["joint_velocity", "joint_effort"],
        "units": {
          "timestamp_ns": "ns",
          "joint_position": "rad",
          "joint_velocity": "rad/s",
          "joint_effort": "Nm"
        },
        "expected_rate_hz": 50,
        "physical_limits": {
          "joint_position": [-3.2, 3.2],
          "joint_velocity": [-5.0, 5.0],
          "joint_effort": [-100.0, 100.0]
        }
      }
    }
  },
  "deduplication": {
    "exact": true,
    "image_near": true,
    "text_near": true,
    "audio_fingerprint": false,
    "delete_duplicate_raw_asset": false
  },
  "report": {
    "json": true,
    "markdown": true,
    "include_per_asset_events": true
  }
}
```

### 12.2 固定约束

- `on_error` 只能是 `quarantine` 或 `drop`。
- `silent_interpolation` 固定为 false；修改该值视为配置错误。
- `audio_fingerprint` 固定为 false；v1 不实现音频近重复。
- `delete_duplicate_raw_asset` 固定为 false。
- 每个 `episode_profiles.*.required` 必须包含 1–4 个合法模态。
- `workers` 范围为 1–64。
- `retry_count` 范围为 0–3。
- 失败率范围均为 `[0, 1]`。
- 未出现在模板中的顶层字段视为错误。
- 模态参数中的未知字段视为错误。

---

## 13. 模块和接口

### 13.1 推荐目录

```text
embodied_clean/
  __init__.py
  cli.py
  config.py
  contracts.py
  errors.py
  orchestrator.py
  registry.py
  snapshot.py
  idempotency.py
  manifest.py
  router.py
  reporting.py
  common/
    fs.py
    hashing.py
    mime.py
    issue.py
    atomic_io.py
  modalities/
    base.py
    image.py
    audio.py
    text.py
    sensor_series.py
  dedup/
    exact.py
    image_hash.py
    text_similarity.py
  tests/
    fixtures/
    test_image.py
    test_audio.py
    test_text.py
    test_sensor.py
    test_orchestrator.py
    test_failure_paths.py
```

### 13.2 核心协议

```python
from typing import Protocol


class ModalityCleaner(Protocol):
    modality: str
    operator_version: str

    def validate_structure(self, asset: RawAsset) -> StructureResult: ...
    def detect_issues(self, asset: RawAsset, structure: StructureResult) -> list[Issue]: ...
    def repair(
        self,
        asset: RawAsset,
        issues: list[Issue],
        config: dict
    ) -> RepairResult: ...
    def fingerprint(self, asset: RawAsset, repaired: RepairResult) -> Fingerprint: ...
    def post_validate(
        self,
        asset: RawAsset,
        repaired: RepairResult,
        config: dict
    ) -> ValidationResult: ...


class Router(Protocol):
    def route(
        self,
        validation: ValidationResult,
        issues: list[Issue],
        duplicate: DuplicateDecision | None
    ) -> RouteDecision: ...
```

### 13.3 编排器伪代码

```python
def run(config_path: str) -> RunResult:
    config = load_and_validate_config(config_path)
    registry = build_operator_registry(config)
    run_dir = create_empty_run_dir(config.output_root)

    assets = freeze_input_snapshot(config.input_root, config)
    tasks = build_tasks(assets, config)

    preliminary = run_parallel(
        tasks,
        worker=lambda task: process_asset_to_fingerprint(task, registry, config),
        max_workers=config.workers
    )
    checkpoint_write(run_dir, "preliminary", preliminary)

    deduped = deduplicate_dataset(preliminary, config)
    checkpoint_write(run_dir, "dedup", deduped)

    final = run_parallel(
        deduped,
        worker=lambda item: post_validate_and_route(item, registry, config),
        max_workers=config.workers
    )
    checkpoint_write(run_dir, "final", final)

    batch = evaluate_batch(final, config.batch)
    if batch.needs_confirmation:
        write_partial_report(run_dir, final, batch)
        return RunResult(status="needs_confirmation", run_dir=run_dir)

    publish_atomically(run_dir, final)
    write_reports(run_dir, final, batch)
    return RunResult(status="success", run_dir=run_dir)
```

### 13.4 资产处理伪代码

```python
def process_asset_to_fingerprint(task, registry, config):
    cleaner = registry.get(task.asset.modality)
    try:
        check_integrity(task.asset, task.snapshot)
        structure = cleaner.validate_structure(task.asset)
        issues = cleaner.detect_issues(task.asset, structure)

        if contains_fatal(issues):
            return quarantine_result(task, issues)

        repaired = cleaner.repair(task.asset, issues, config)
        fingerprint = cleaner.fingerprint(task.asset, repaired)
        return PreliminaryResult(task, issues, repaired, fingerprint)

    except RetryableIOError as error:
        return retry_then_quarantine(task, error, config.retry_count)
    except ValidationError as error:
        return fatal_result(task, error.to_issue())
```

---

## 14. CLI 规范

### 14.1 命令

```bash
python -m embodied_clean run \
  --config /data/config/p3-clean.json \
  --input /data/raw \
  --manifest /data/raw/input_manifest.jsonl \
  --output /data/runs/p3-run-001
```

### 14.2 子命令

| 命令 | 功能 |
|---|---|
| `run` | 执行完整的 C00–C11 |
| `inspect` | 只输出快照和结构检测结果，不写清洗产物 |
| `validate-config` | 只校验配置 |
| `verify-run` | 校验已完成 run 的所有 checksum 和 manifest |
| `resume` | 从 checkpoint 继续执行 |

CLI 参数优先级固定为：

```text
显式 CLI 参数 > 配置文件字段 > 手册默认值
```

`--input`、`--manifest`、`--output` 任一提供时覆盖配置中的同名字段。未提供且配置中也缺失时，启动失败并返回退出码 1。`--manifest` 未提供时使用目录扫描规则。

### 14.3 退出码

| 退出码 | 含义 |
|---:|---|
| 0 | success |
| 1 | 配置、环境或内部错误 |
| 2 | needs_confirmation 或 manual_review 超阈值 |
| 3 | verify-run 发现数据损坏或 checksum 不一致 |

---

## 15. 错误处理与重试

### 15.1 可重试错误

- `OSError` 且 errno 为临时 I/O 错误。
- 本机子进程超时。
- 文件锁暂时不可用。

### 15.2 不可重试错误

- 文件不存在。
- MIME 不允许。
- 文件解码失败。
- schema 错误。
- 单位缺失。
- 时间戳不单调。
- 文本编码未知。

### 15.3 默认策略

| 条件 | 动作 |
|---|---|
| 单个 fatal | quarantine，继续处理其他资产 |
| 单个 reviewable | manual_review |
| 配置 `on_error=drop` 且 fatal | 只记录 dropped，不复制内容 |
| 资产失败率超阈值 | 停止发布，状态 needs_confirmation |
| 必需模态整批缺失 | 配置错误，退出 1 |

---

## 16. 报告字段

### 16.1 cleaning_report.json

```json
{
  "run_id": "p3-run-001",
  "status": "success",
  "config_hash": "sha256:...",
  "operator_versions": {
    "image": "p3-image-v1.0.0",
    "audio": "p3-audio-v1.0.0",
    "text": "p3-text-v1.0.0",
    "sensor_series": "p3-sensor-v1.0.0"
  },
  "input": {
    "assets": 0,
    "episodes": 0
  },
  "output": {
    "accepted": 0,
    "quarantined": 0,
    "manual_review": 0,
    "dropped": 0
  },
  "issues_by_code": {},
  "duplicates": {
    "groups": 0,
    "assets": 0
  },
  "stage_timings_ms": {},
  "failures": [],
  "paths": {
    "accepted_manifest": "clean/accepted/manifest.jsonl",
    "quarantine_manifest": "clean/quarantine/manifest.jsonl",
    "review_manifest": "clean/review/manifest.jsonl",
    "episode_manifest": "clean/episode_manifest.jsonl"
  }
}
```

### 16.2 每个资产必须记录

- `asset_id` 和 `episode_id`。
- 模态和状态。
- 原始路径、清洗路径。
- 原始 checksum 和清洗 checksum。
- 所有 issue code 和定位。
- 所有 repair code 和规则版本。
- 重复关系。
- 结构检测结果。
- 每阶段耗时。
- task key、config hash 和 operator version。

---

## 17. 测试与验收

### 17.1 必需 fixture

| Fixture | 内容 | 期望结果 |
|---|---|---|
| `healthy_four_modal` | 健康图像、WAV、UTF-8 文本、CSV 传感器 | 全部 accepted |
| `corrupt_image` | 截断 PNG | image quarantine，其他资产正常 |
| `duplicate_images` | 两张相同图和一张近重复图 | 一张 accepted，其余 duplicate |
| `audio_bad` | 无音频流、全静音、时间戳倒序 | 分别验证 fatal/review/fatal |
| `text_bad_encoding` | GB18030 文本、BOM、NUL 字符 | 修复为 UTF-8 accepted |
| `text_unknown_encoding` | 随机二进制冒充 txt | quarantine |
| `sensor_duplicate_ts` | 相同重复行和冲突重复行 | 相同行修复，冲突行 review |
| `sensor_nonfinite` | 必需列 NaN 和可选列 Inf | 必需列 quarantine，可选项清洗 |
| `sensor_nonmonotonic` | 时间戳倒退 | quarantine |
| `manifest_duplicate_id` | 两资产使用相同 asset_id | 整个 run 配置错误退出 |
| `empty_episode_requirement` | 缺少所有模态 | 配置错误或 episode review，依据 batch 规则 |

### 17.2 单元测试要求

- 每个 issue code 至少一个触发测试。
- 每个 repair code 至少一个成功和一个失败测试。
- 所有阈值测试覆盖临界值 `threshold-1`、`threshold`、`threshold+1`。
- 所有 hash 使用固定 fixture 验证预期值。
- 输入资产 SHA-256 在清洗前后保持一致。
- manifest 排序稳定。

### 17.3 集成测试命令

```bash
python -m pytest tests -q
python -m embodied_clean validate-config --config tests/fixtures/valid-config.json
python -m embodied_clean inspect --input tests/fixtures/healthy_four_modal
python -m embodied_clean run --config tests/fixtures/valid-config.json --input tests/fixtures/healthy_four_modal --output /tmp/p3-healthy
python -m embodied_clean verify-run --run /tmp/p3-healthy
```

### 17.4 验收标准

1. 四类模态均能完成 C00–C11。
2. 每个资产恰有一个最终状态。
3. accepted 资产都有 clean_uri、clean_checksum、qc 和 lineage。
4. 所有损坏 fixture 不会进入 accepted。
5. 去重不删除原始文件。
6. 传感器数据没有隐式插值。
7. 文本没有被语义改写。
8. 同一 task_key 重跑 cache hit。
9. 输出目录禁止覆盖。
10. 中途中断不会留下可见的半成品 clean 目录。
11. manifest 中所有 checksum 均通过 verify-run。
12. verify-run 退出码符合预期。
13. episode_manifest 与其资产清单逐条一致。

---

## 18. 开发实施顺序

### 第 1 周：基础设施和通用清洗

1. 创建目录和 Python 包。
2. 实现 `contracts.py`、`errors.py`、`config.py`。
3. 实现配置文件校验。
4. 实现快照、SHA-256、MIME、原子写和 manifest。
5. 实现 issue、状态机和幂等键。
6. 完成配置和基础单元测试。

周验收：配置模板可校验，坏配置退出码为 1，`inspect` 可生成资产列表。

### 第 2 周：图像、文本和去重

1. 实现 image cleaner。
2. 实现 text cleaner。
3. 实现 exact dedupe、dHash 和文本哈希。
4. 完成图像损坏、文本编码、重复图像 fixture。
5. 实现 C03–C10 对应测试。

周验收：图像和文本能完成检测、修复、复检和隔离。

### 第 3 周：音频和传感器

1. 实现 audio cleaner。
2. 实现 sensor cleaner 和 sensor profile。
3. 实现 Parquet 输出。
4. 完成静音、截断 WAV、非单调时间戳和 NaN fixture。

周验收：四类模态均可独立清洗。

### 第 4 周：完整编排和验收

1. 完成 C00–C11 orchestrator。
2. 实现 checkpoint 和 resume。
3. 实现批次门控和 needs_confirmation。
4. 实现 JSON/Markdown 报告。
5. 执行全部集成测试。
6. 执行 verify-run。
7. 编写运维说明和算子版本记录。

周验收：全部验收标准通过，开发人员可独立执行 `run`、`resume` 和 `verify-run`。

---

## 19. Definition of Done

P3 数据清洗阶段完成必须同时满足：

- 四模态清洗接口已实现并有测试。
- 每个问题都有稳定错误码、严重级别和明确路由。
- 每个自动修复都有规则版本和修复记录。
- 所有原始数据保持不变。
- 所有 accepted 资产可被复检。
- 去重关系可追溯。
- 批次异常可暂停并输出结构化确认请求。
- 中断安全、幂等和原子发布已验证。
- `pytest` 全部通过。
- `verify-run` 返回 0。
- 健康 fixture 达到 100% accepted。
- 所有损坏 fixture 均进入预期状态。

满足以上条件后，P3 可以被下游标准化、质检、标注或对齐阶段直接消费，无需开发人员再补做需求判断。
