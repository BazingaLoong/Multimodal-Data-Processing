# 具身智能数据算子参考手册

本文档覆盖 `embodied_pipeline/algorithms/` 下全部 16 个已开发算子。文档描述的是算法层接口；MCAP 文件读取、ROS2 消息反序列化、任务编排与报告持久化由上层模块负责。

## 1. 公共约定

### 1.1 时间、数组与单位

- 时间戳统一使用非负 `int64` 纳秒。除“时间戳回退检测”外，时序算子通常要求时间戳严格递增。
- 时序矩阵统一采用 `[采样数, 通道数]`；Jacobian 采用 `[采样数, 任务维度, 关节数]`。
- 角位置默认单位为弧度，线位移默认单位为米，力为牛顿，力矩为牛米。算法不会自动猜测或换算错误单位。
- 输入中的 `NaN`、`Inf`、维度不一致和非法阈值通常抛出 `ValueError`。这是输入契约错误，不应降级为普通质检失败。
- 报告中的 `valid` 表示在当前阈值下是否通过；`checkable=false` 表示证据不足，不能解释为数据正常。

### 1.2 严重度

动作安全类算子采用统一的四级严重度：

- `0 / normal`：未达到预警阈值。
- `1 / warning`：接近限制，通常保留数据并告警。
- `2 / serious`：达到或超过物理/业务限制，默认作为裁剪候选。
- `3 / critical`：显著越限、明确碰撞或秩缺失等高风险情况。

`reject_level` 决定 `valid` 的拒绝门槛，默认值通常为 `2`。降低到 `1` 会提高召回率但增加误报；提高到 `3` 会只拒绝最严重事件。

### 1.3 推荐处理顺序

1. 先做 MCAP CRC 与 topic 完整性检查，确认容器和必需数据可读。
2. 按物理记录顺序检查时间戳回退，同时统计有效时长和丢帧。
3. 解码消息后执行图像、多视觉、动作安全和发呆检测。
4. 汇总所有无效事件，通过无效片段裁剪生成连续有效段。
5. 对每个有效段独立做时间戳对齐和动作平滑，禁止跨段插值或平滑。
6. 从 URDF 读取关节链与关节顺序，输出关节空间和末端空间两套动作，并执行归一化。

## 2. 数据有效性检测

### 2.1 时间戳回退检测 `timestamp_rollback.py`

**入口函数**

- `validate_rollback_options(rollback_tolerance_ns)`
- `classify_timestamp_delta(delta_ns, rollback_tolerance_ns)`

**输入契约**

`delta_ns` 必须由同一 topic 在 MCAP 物理记录顺序中的相邻时间戳相减得到。不能先按时间排序，否则排序会掩盖真正的回退。`rollback_tolerance_ns` 必须非负。

**执行逻辑**

1. 若 `delta_ns < -rollback_tolerance_ns`，分类为 `rollback`，表示超过容差的正式回退。
2. 若 `-rollback_tolerance_ns <= delta_ns < 0`，分类为 `minor_backtrack`，表示容差内时钟抖动。
3. 若 `delta_ns == 0`，分类为 `duplicate`。
4. 其余情况分类为 `forward`。

**关键参数控制**

- `rollback_tolerance_ns=0`：任何负跳变都被视为正式回退，最严格。
- 容差增大：可吸收硬件时钟同步造成的小幅负跳变，但也可能掩盖真实的小回退。
- 推荐依据时间同步误差分布标定，例如对 P99.9 负抖动留少量裕量，而不是直接使用采样周期。

**输出语义与边界**

分类函数只做单个差值判定，不累计事件、不修复时间戳。`minor_backtrack`、`duplicate` 和 `rollback` 均不能贡献正向有效时长；是否切分连续片段由有效时长算子决定。

```python
kind = classify_timestamp_delta(current_ns - previous_ns, rollback_tolerance_ns=1_000_000)
```

### 2.2 有效时长检测 `effective_duration.py`

**入口函数**

- `duration_thresholds_ns(min_duration_sec, max_gap_sec)`
- `add_effective_interval(state, delta_ns, max_gap_ns)`
- `split_segment(state)` / `finalize_duration(state)`
- `seconds(nanoseconds)`

**执行逻辑**

对相邻时间差执行以下状态转移：

- `delta_ns <= 0`：返回 `ignored`，不累计时长。
- `delta_ns > max_gap_ns`：结算当前连续片段，返回 `gap`。
- `0 < delta_ns <= max_gap_ns`：同时累加 `effective_duration_ns` 与 `current_segment_duration_ns`，返回 `duration`。

总有效时长公式为所有有效正向区间之和，而不是 `max(timestamp)-min(timestamp)`。最长连续时长是每个由回退或超长 gap 切开的片段时长最大值。

**状态字段**

- `effective_duration_ns`：全部有效区间累计值。
- `current_segment_duration_ns`：当前未结算片段累计值。
- `longest_continuous_duration_ns`：已结算片段最大值。
- `segment_count`：调用 `split_segment` 的次数，由上层统一定义是否包含末尾片段。

**关键参数控制**

- `min_duration_sec`：上层最终通过条件使用的最小时长，本模块只负责转换为纳秒。
- `max_gap_sec`：控制连续片段边界。过小会把正常抖动切碎，过大会把采集中断计入有效时长。
- `round(sec * 1e9)`：避免在大量区间累计时引入秒级浮点误差。

**边界说明**

重复时间戳不加时长且不主动切段；回退应由上层先分类并调用 `split_segment`。扫描结束必须调用 `finalize_duration`，否则最后一个片段不会进入最长时长统计。

## 3. 数据完整性检测

### 3.1 MCAP CRC 校验 `crc_validation.py`

**入口函数**

- `new_crc_scan_stats()`
- `iter_crc_validated_messages(source, timestamp_source, topic_filter, stats)`
- `build_crc_report(stats, valid, error, require_crc)`

**校验范围**

- Chunk 的 `uncompressed_crc`：先验证再解压并产出内部记录。
- DataEnd 的 `data_section_crc`：由 MCAP `StreamReader(validate_crcs=True)` 验证。
- Footer 的 summary CRC 不属于消息 payload 保护范围，因此不计入 `data_protected`。

**执行逻辑**

1. 使用 `emit_chunks=True` 保留 Chunk 边界和 CRC 元数据。
2. 对每个 Chunk 调用 `breakup_chunk(validate_crc=True)`，CRC 不匹配时立即抛出 MCAP 异常。
3. 建立 `channel_id -> Channel` 映射；消息引用未知 channel 时拒绝文件。
4. 对所有 topic 统计实收消息数；仅对 `topic_filter` 中的消息向下游产出。
5. 根据 DataEnd 和 Chunk CRC 覆盖情况生成报告。

**关键参数控制**

- `timestamp_source`：必须是 MCAP Message 的 `log_time` 或 `publish_time` 字段名，由上层约束。
- `topic_filter=None`：产出全部消息；集合只限制向下游产出，不影响全局 topic 计数。
- `require_crc=True`：上层应在 `data_protected=false` 时判失败；`False` 仅表示允许“无 CRC 但可读”的历史文件。

**覆盖等级**

- `data_section`：存在覆盖数据段的 DataEnd CRC。
- `all_chunks`：无数据段 CRC，但每个 Chunk 都有 CRC。
- `partial_chunks`：只有部分 Chunk 有 CRC，不能视为全数据受保护。
- `none`：没有可用于 payload 完整性判断的 CRC。

CRC 只能检测字节级损坏，不能证明消息语义正确，也不能替代丢帧和 topic 完整性检测。

### 3.2 丢帧检测 `frame_loss.py`

**入口函数**

- `validate_frame_loss_options(...)`
- `classify_sequence_delta(previous, current)`
- `estimate_timestamp_loss(delta_ns, expected_rate_hz, tolerance_ratio)`
- `build_topic_frame_loss_report(...)`
- `build_file_frame_loss_report(...)`
- `parse_expected_rates(values)`

**证据优先级**

1. 若 sequence 曾变化且扫描期间没有重置，使用 uint32 sequence 精确估算。
2. 否则若配置了 topic 期望频率，使用相邻时间差估算。
3. 两类证据都不可用时返回 `checkable=false`，不伪造零丢帧结论。

**sequence 逻辑**

使用 `(current - previous) & 0xFFFFFFFF` 计算前向距离，因此 `2^32-1 -> 0` 是正常回绕。距离为 0 表示 sequence 不变，1 表示连续，`(1, 2^31)` 表示缺帧，较大的反向距离视为发布端重置。

**时间间隔逻辑**

期望周期为 `1e9 / expected_rate_hz`。间隔不超过 `周期 × (1+tolerance_ratio)` 时不计丢帧；超过后用 half-up 规则估计跨越的周期数，再减去已收到的当前帧。

**关键参数控制**

- `expected_rates_hz`：逐 topic 期望频率；必须来源于传感器配置或数据协议，不能从缺帧后的样本均值反推。
- `frame_gap_tolerance_ratio`：允许周期抖动的相对比例。增大会降低误报，也会降低对短缺口的敏感度。
- `max_frame_loss_ratio`：`lost / (received + lost)` 的通过阈值，范围 `[0,1]`。

**边界说明**

时间戳方法只能估算；降频、事件相机、按需发布 topic 不应配置固定期望频率。聚合报告只统计 `checkable=true` 的 topic。

### 3.3 Topic 完整性检测 `topic_integrity.py`

**入口函数**

- `build_topic_integrity_report(expected_topics, declared_topics, message_counts, strict)`

**执行逻辑**

- `present_topics`：消息数大于 0 的 topic。
- `missing_topics = expected_topics - present_topics`。
- `empty_topics = declared_topics - present_topics`。
- `unexpected_topics = declared_topics - expected_topics`；仅在配置了期望集合时计算。
- 非严格模式只因缺失期望 topic 失败；严格模式还会因非预期 topic 失败。

**关键参数控制**

- `expected_topics`：任务最小数据契约。空集合表示不要求固定 topic 集合。
- `strict=False`：允许 bag 中存在辅助或诊断 topic，通常适合采集质检。
- `strict=True`：要求声明集合与期望集合一致，适合固定 schema 发布前验收。

已声明但零消息的 topic 会同时出现在 `missing_topics` 与 `empty_topics`：前者说明任务输入缺失，后者说明 MCAP 元数据存在但没有有效载荷。

## 4. 动作突变与安全检测

### 4.1 动作突变检测 `action_discontinuity.py`

**入口函数**

- `detect_action_discontinuities(timestamps_ns, actions, ...)`

**执行逻辑**

1. 校验动作矩阵和严格递增时间戳。
2. 对 `continuous_indices` 指定的周期通道执行相位展开，避免 `+π -> -π` 被误判为跳变。
3. 使用真实 `dt` 计算逐级后向差分：步长、一阶、二阶、三阶变化率。
4. 各通道绝对值除以对应限制，得到无量纲比值。
5. 将相邻异常采样合并为事件，记录峰值、通道、持续时间和严重度。

**关键参数控制**

- `action_mode`：仅用于报告解释，不改变数学计算。
- `step_limits`：单采样跳变限制；能直接发现编码错位和目标瞬移。
- `first/second/third_derivative_limits`：按动作语义对应速度、加速度、jerk 或其更高阶导数。
- `warning_ratio`：达到限制的预警比例，必须在 `(0,1)`。
- `critical_ratio`：超过限制后的关键阈值，必须大于 1。
- `min_consecutive_samples`：warning 级事件的最小连续样本数；serious/critical 不受此过滤，避免漏掉单点大突变。
- `reject_level`：决定报告是否通过。

**边界说明**

未配置的指标不会被检查；所有限制都未配置时返回不可检测。使用实际时间差可适配非均匀采样，但极小 `dt` 会放大导数，因此应先完成时间戳质量检查。

### 4.2 碰撞分级检测 `collision_severity.py`

**入口函数**

- `detect_collision_severity(timestamps_ns, ...)`

**证据类型**

- 直接证据：接触标志、最小距离达到碰撞阈值、力或冲量达到关键阈值。
- 动力学证据：关节力矩残差相对限制的比值。
- 执行证据：跟踪误差相对限制的比值。
- 运动证据：动作突变算子产生的归一化异常比值。

**执行逻辑**

力向量先取范数；冲量使用相邻力范数的梯形积分。逐关节残差和误差先除以各自限制，再取每帧最大比值。算法按证据强度和证据类别数分级，并把连续异常采样合并为事件。

**关键参数控制**

- `distance_warning_m` / `collision_distance_m`：前者必须大于后者。前者控制近碰预警，后者表示接触几何阈值。
- `force_warning_n` / `force_critical_n`：提供力数据时必须成对配置。
- `impulse_warning_ns` / `impulse_critical_ns`：仅在提供力数据时有效，也必须成对配置。
- `torque_residual_limits` / `tracking_error_limits`：可用标量或逐关节向量。
- `ratio_warning` / `ratio_critical`：控制归一化证据分级。
- `min_warning_samples`：抑制单点轻微噪声；强证据不会因该参数被静默忽略。

**边界说明**

算法是离线数据分级，不替代机器人实时碰撞停止。只有间接证据时报告应解释为“疑似碰撞/执行异常”；接触传感器本身也可能抖动，应结合持续时间和其他证据标定。

### 4.3 关节极限检测 `joint_limit.py`

**入口函数**

- `detect_joint_limits(timestamps_ns, joint_positions, ...)`

**执行逻辑**

1. 连续关节先做相位展开，但不检查位置上下界。
2. 非连续关节检查软限位与硬限位。
3. 若未提供速度/加速度，则按真实 `dt` 从位置/速度后向差分。
4. 检查速度、加速度和力矩相对限制的比值。
5. 用当前位置与速度做短时线性外推，检查预测越限。
6. 若提供最大制动加速度，按 `v²/(2a)` 计算制动距离并与剩余边界距离比较。

**关键参数控制**

- `lower_limits` / `upper_limits`：非连续关节必须是有限值；顺序必须匹配 `joint_names`。
- `soft_margins`：显式逐关节软边界距离；未提供时使用关节范围乘 `soft_margin_ratio`。
- `velocity/acceleration/torque_limits`：未提供的物理量不做对应限制检查。
- `prediction_horizon_sec`：0 关闭线性外推；增大可提前发现风险，但对模型误差更敏感。
- `braking_acceleration_limits`：未提供时不猜测制动能力，也不做制动距离判定。
- `warning_ratio` / `critical_ratio` / `reject_level`：控制统一严重度和拒绝门槛。

**边界说明**

URDF 中的 effort/velocity/position 限制可作为初始值，但真实控制器限制可能更严格。差分估计会放大编码器噪声，建议优先使用驱动器提供的速度，并在标定集上验证阈值。

### 4.4 奇点检测 `singularity.py`

**入口函数**

- `detect_singularities(timestamps_ns, jacobians, ...)`

**执行逻辑**

1. 缺少 Jacobian 时返回 `checkable=false`，不把缺数据判为正常。
2. 用 `characteristic_length_m` 归一化 Jacobian 的线速度行，减少米与弧度量纲混合。
3. 对每帧做 SVD，计算最小奇异值、条件数和数值秩。
4. 秩低于 `expected_rank` 时直接标记高风险。
5. 可选使用阻尼最小二乘逆 `Jᵀ(JJᵀ+λ²I)⁻¹`，评估给定任务速度导致的关节速度放大。
6. 合并连续风险采样并输出事件。

**关键参数控制**

- `linear_rows`：Jacobain 中线速度行索引，必须与调用方 Jacobian 定义一致。
- `characteristic_length_m`：机器人任务尺度；会直接改变归一化奇异值和条件数。
- `expected_rank` / `rank_tolerance`：数值秩判定参数。
- `sigma_warning/serious/critical`：越小风险越高，必须满足 `critical < serious < warning`。
- `condition_warning/serious/critical`：越大风险越高，必须严格递增。
- `damping`：DLS 阻尼。增大可抑制关节速度爆炸，但引入更大任务空间跟踪误差。
- `joint_velocity_limits`：只有提供任务 twist 时才用于速度放大判定。

**边界说明**

阈值依赖 Jacobian 定义、机械臂尺度和任务自由度，不能跨机器人直接复用。几何接近奇点与“当前任务方向不可执行”并不完全等价，因此建议同时保留 SVD 指标和任务速度放大指标。

## 5. 数据内容可用性检测

### 5.1 无效图像过滤 `invalid_image_filter.py`

**入口函数**

- `analyze_image_usability(image, ...)`
- `filter_invalid_images(images, **kwargs)`

**执行逻辑**

图像先转换为 0–255 灰度表示，并记录有限像素比例。随后检查尺寸、暗像素比例、亮像素比例、灰度标准差、直方图熵和梯度锐度。任一硬性规则失败即把图像标记为不可用，同时保留全部失败原因和指标，便于重新标定。

**关键参数控制**

- `min_width` / `min_height`：过滤缩略图、解码残片或错误分辨率。
- `min_finite_ratio`：浮点图像中有限像素最低比例。
- `dark_threshold` / `bright_threshold`：定义暗、亮像素的灰度边界。
- `max_dark_ratio` / `max_bright_ratio`：控制全黑、遮挡、过曝过滤强度。
- `min_contrast_std`：灰度标准差下限。
- `min_entropy_bits`：内容信息量下限。
- `min_gradient_sharpness`：梯度强度下限，对失焦和运动模糊敏感。

**边界说明**

深度图、热成像和分割 mask 不应直接套用 RGB 默认阈值。暗场任务可能天然具有低亮度和低熵，必须按相机和场景分层标定。

### 5.2 多视觉空间对齐检测 `multiview_alignment.py`

**入口函数**

- `detect_multiview_alignment(projection_matrices, image_points, ...)`

**输入契约**

每个相机需要一个 `3×4` 投影矩阵和形状 `[点数,2]` 的同名二维观测。不同相机中的同一行必须表示同一个空间对应点；不可见点可使用非有限值表示。

**执行逻辑**

1. 检查相机集合、矩阵形状、对应点数量和时间同步差。
2. 对每个具有足够多视角观测的点，用 DLT 三角化三维齐次坐标。
3. 把三维点重投影回各相机，计算像素误差。
4. 统计可三角化覆盖率、重投影内点率、中位误差和 P95 误差。
5. 可选检查各相机深度为正。

**关键参数控制**

- `max_sync_delta_ns`：相机时间戳最大跨度；过大会把运动物体位移误认为标定误差。
- `min_correspondences`：参与判定的最少对应点数。
- `min_coverage_ratio`：成功三角化点占总点数的下限。
- `reprojection_inlier_threshold_px`：单观测内点阈值。
- `min_inlier_ratio`：全部有效重投影中的内点比例下限。
- `max_median_error_px` / `max_p95_error_px`：整体和尾部误差限制。
- `require_positive_depth`：启用后拒绝落在相机后方的重建点。

**边界说明**

该算子要求上游已完成特征或标定板对应关系构建；它不负责匹配点。静态场景不能充分暴露时间偏移，动态标定序列更适合联合验证时空对齐。

### 5.3 发呆区间检测 `idle_interval.py`

**入口函数**

- `detect_idle_intervals(timestamps_ns, ...)`

**执行逻辑**

算法分别构造“关节无运动”“动作命令无变化”“视觉无变化”“任务进度无增长”等证据。只有任务处于活动状态、不是允许等待状态，并且可用证据一致表明停滞时，采样才进入候选区间。候选区间会在超长采样 gap 处断开，再按持续时间分为 warning、serious、critical。

**关键参数控制**

- `motion_velocity_thresholds`：逐关节静止速度阈值。
- `action_change_thresholds`：动作变化绝对阈值；未提供动作时对应证据不可用。
- `visual_change_threshold`：视觉变化得分小于等于此值视为静止。
- `progress_epsilon`：相邻进度变化小于等于此值视为无进展。
- `task_active_mask`：只在任务应执行时检测。
- `allowed_wait_mask`：显式豁免等待、抓取稳定、人工确认等合法停顿。
- `min_idle_duration_sec` / `serious_duration_sec` / `critical_duration_sec`：必须递增。
- `max_sample_gap_sec`：禁止跨数据中断合并事件。

**边界说明**

仅凭机器人静止不能区分发呆与计划等待。生产使用应至少提供任务状态或允许等待掩码，并优先融合动作、视觉和任务进度中的两类以上证据。

## 6. 标注前预处理

### 6.1 时间戳对齐 `timestamp_alignment.py`

**入口函数**

- `align_time_series(streams, required_streams=None, target_hz=None, default_target_hz=30.0, ...)`

**流输入字段**

- 必需：`timestamps_ns`、`values`、`signal_type`。
- 可选：`clock_scale`、`clock_offset_ns`、`max_source_delta_ns`、`max_hold_ns` 等逐流覆盖参数。
- 支持信号类型包括连续量、角度、四元数、离散量、图像和其他保持型信号；具体集合以源码 `SUPPORTED_SIGNAL_TYPES` 为准。

**基准频率策略**

- 显式传入 `target_hz` 时使用该值。
- 未指定时，估计所有必需流的采样率，选择其中最低频率。
- 无法估计必需流频率时回退到 `default_target_hz=30.0`。

**执行逻辑**

1. 先用 `mapped = round(raw * clock_scale + clock_offset_ns)` 统一时钟域。
2. 用所有必需流公共时间范围构建固定频率时间轴，不做外推。
3. 连续信号线性插值；角度按最短周期路径插值；四元数使用 SLERP；离散/图像信号使用有限时间保持或最近源样本。
4. 每个目标采样保留源索引、源时间差、插值/保持标志和有效掩码。
5. 必需流任一无效时，该目标时刻整体无效。

**关键参数控制**

- `target_hz`：增大可提高时间分辨率，但不会创造真实信息，并增加重复保持样本。
- `default_target_hz`：只在无法从必需流估频时使用，默认 30 Hz。
- `default_max_source_delta_ns`：连续插值或最近匹配允许的最大源距离。
- `default_max_hold_ns`：图像、状态等保持型数据允许的最大陈旧时间。
- `clock_scale` / `clock_offset_ns`：用于已知时钟漂移和偏移校正；参数错误会系统性破坏对齐。

**边界说明**

默认策略是“最低频必需模态为基准”，并保留各模态原始数据及来源索引。算法不估计未知时钟偏移；需要先用硬件同步、触发信号或离线标定得到映射参数。

### 6.2 动作平滑 `action_smoothing.py`

**入口函数**

- `smooth_actions_ema(actions, alpha=0.3, segment_ids=None, ...)`

**执行逻辑**

对每个连续有效段执行因果指数移动平均：`y[t] = alpha*x[t] + (1-alpha)*y[t-1]`。段首直接使用原值，禁止把前一有效段状态带入后一段。连续角度先展开后平滑，并保持连续展开表示，避免在边界重新产生跳变；如控制接口要求固定周期范围，应由输出适配层在使用前显式重新包络。离散通道完全保留原值。

**关键参数控制**

- `alpha`：越接近 1 越忠于原始动作、平滑越弱；越接近 0 越平滑、相位滞后越大。
- `segment_ids`：标识连续片段；发生变化时重置滤波器状态。
- `continuous_indices`：周期角通道索引。
- `discrete_indices`：夹爪开关、模式位等禁止平滑的通道。
- `max_deviation`：平滑值相对原值的逐通道最大偏离，限制滤波造成的轨迹漂移。
- `lower_limits` / `upper_limits`：最终安全裁剪边界，不应替代上游越限检测。

**边界说明**

EMA 是因果基线，适合标注前预处理和在线一致性；它会引入滞后。若需要零相位离线滤波，必须另行设计并避免跨片段泄漏未来信息。

### 6.3 无效片段裁剪 `invalid_segment_crop.py`

**入口函数**

- `build_valid_segments(timestamps_ns, invalid_events, ...)`

**执行逻辑**

1. 将事件严重度名称或数值统一为等级。
2. 仅接收等级达到 `minimum_event_level` 的事件。
3. 从事件时间或样本索引解析区间，并在前后增加保护 padding。
4. 对重叠或相邻无效区间求并集，同时合并原因。
5. 取其补集得到有效片段。
6. 删除短于 `min_valid_duration_sec` 的碎片，并在报告中保留删除记录。

**关键参数控制**

- `minimum_event_level=2`：默认裁剪 serious/critical，保留 warning。
- `padding_before_ns` / `padding_after_ns`：吸收检测延迟和事件边缘污染。
- `reason_padding_ns`：按原因覆盖默认 padding，例如碰撞可使用更长后置恢复区间。
- `min_valid_duration_sec`：防止产生不适合训练的过短片段。

**边界说明**

该算子只生成索引和时间边界，不原地删除原始数据。下游必须按同一片段 ID 同步裁剪所有模态，之后再独立对齐和平滑，避免跨无效区间插值。

### 6.4 动作空间统一、转换与归一化 `action_space_transform.py`

**入口函数**

- `load_urdf_chain(source, base_link, end_effector_link)`
- `forward_kinematics(model, joint_positions)`
- `normalize_symmetric(values, scales, clip=False)`
- `build_dual_action_space(model, joint_states, action_values, ...)`

**URDF 解析逻辑**

从文件路径或 XML 字符串读取 URDF；按 `child -> parent` 从末端反向追溯至基座，再翻转得到运动链。支持 fixed、revolute、continuous、prismatic；其他关节类型显式拒绝。运动关节顺序由链上的 URDF 顺序唯一决定，输入 `source_joint_names` 仅用于安全重排。

**双动作空间逻辑**

- 关节空间始终保留：支持绝对关节位置或关节增量表示。
- 末端空间由前向运动学得到：将当前状态和目标状态分别映射为 SE(3)，再计算位置增量与旋转向量增量。
- 可选夹爪通道独立附加和归一化。
- 原始值、重排值、物理量输出和归一化输出并存，保证可追溯性。

**关键参数控制**

- `base_link` / `end_effector_link`：确定唯一运动链；配置错误时拒绝，而不是猜测末端。
- `source_joint_names`：消息中的关节名顺序。必须覆盖目标链全部运动关节，防止仅按数组位置造成静默错位。
- `source_representation`：决定 `action_values` 是绝对关节目标还是关节增量。
- `control_dt_sec`：用于有时间语义的转换和元数据记录，必须与控制周期一致。
- `joint_delta_scales`：逐关节对称归一化尺度。
- `ee_delta_scales`：末端位置三维与旋转向量三维的六维尺度。
- `gripper_limits`：夹爪物理上下界，用于映射到规范范围。
- `normalize`：是否生成归一化视图；关闭时仍输出物理动作空间。
- `clip_normalized`：是否裁剪到规范区间。启用便于模型输入稳定，但会隐藏真实越界幅度；质检报告必须保留裁剪前值。

**边界说明**

当前实现只从关节目标通过 FK 生成末端动作，不执行逆运动学，因此不会把任意末端目标转换成关节目标。URDF 提供的是名义运动学；工具坐标系、基座外参、关节零位偏差和柔性误差需由标定系统保证。

## 7. 参数标定与验收建议

- 从按机器人、传感器、任务和采集版本分层的正常数据建立指标分布，阈值不可只用全局均值。
- 准备含已知回退、丢帧、遮挡、碰撞、奇点和合法等待的注入集，分别统计事件级 precision/recall。
- 对 `warning_ratio`、`reject_level`、padding、目标频率和平滑 `alpha` 做消融，至少报告数据保留率、任务成功率和动作误差。
- 固化 URDF 哈希、topic schema、参数配置、代码版本和原始 MCAP 哈希，确保报告可复现。
- 阈值变更后重新跑回归集。特别关注连续关节回绕、sequence uint32 回绕、空 topic、单帧片段、非均匀采样和缺失证据等边界样本。

## 8. 相关设计文档

- [动作突变、碰撞、关节极限与奇点检测设计](action-safety-detection-design.md)
- [无效图像、多视觉对齐与发呆检测设计](content-usability-detection-design.md)
- [时间戳对齐、动作平滑、裁剪与动作空间转换设计](pre-annotation-preprocessing-design.md)
