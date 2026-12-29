"""ROS2 MCAP 丢帧检测算法。

证据优先级为“可用 sequence > 已配置期望频率 > 不可检测”。MCAP sequence 是
uint32，正常回绕必须与发布端重置区分；只有 sequence 曾发生变化且全程没有重置
时，才使用它做精确缺口计数。sequence 恒定、不可用或发生重置时，若配置了 topic
期望频率，则退化为基于相邻时间间隔的估算。两类证据都不存在时显式返回
``checkable=False``，不会把“未知”伪装成“零丢帧”。

本模块不保存逐消息状态。上层扫描器负责维护上一时间戳、上一 sequence、缺口示例
及累计计数，再调用报告函数生成稳定输出。
"""

from __future__ import annotations

import math
from typing import Iterable


def validate_frame_loss_options(
    expected_rates_hz: dict[str, float],
    frame_gap_tolerance_ratio: float,
    max_frame_loss_ratio: float,
) -> None:
    """校验期望频率、间隔容差和最大允许丢帧率。

    ``expected_rates_hz`` 的键必须是非空 topic，值必须为正有限频率；
    ``frame_gap_tolerance_ratio`` 是非负相对裕量；``max_frame_loss_ratio`` 是
    ``lost / (received + lost)`` 的接受上限，必须位于闭区间 ``[0, 1]``。
    """
    # 先检查有限性，避免 NaN 绕过后续范围比较。
    if not math.isfinite(frame_gap_tolerance_ratio) or not math.isfinite(max_frame_loss_ratio):
        raise ValueError("丢帧数值参数必须是有限数值")
    if frame_gap_tolerance_ratio < 0 or not 0 <= max_frame_loss_ratio <= 1:
        raise ValueError("丢帧间隔容差必须 >= 0，最大丢帧率必须在 [0, 1]")
    if any(not topic or not math.isfinite(rate) or rate <= 0 for topic, rate in expected_rates_hz.items()):
        raise ValueError("expected_rates_hz 必须是非空 topic 到正有限 Hz 的映射")


def estimate_timestamp_loss(
    delta_ns: int,
    expected_rate_hz: float,
    tolerance_ratio: float,
) -> int:
    """根据期望周期估算一个正向时间间隔中的丢帧数。

    间隔未超过 ``周期 × (1 + tolerance)`` 时返回 0。超过阈值后采用 half-up
    取整估算跨越周期数，避免 Python ``round`` 的 bankers rounding 少估半周期。

    Args:
        delta_ns: 相邻消息的正向时间差。非正值返回零，不参与估算。
        expected_rate_hz: 由传感器配置或采集协议提供的期望频率。
        tolerance_ratio: 允许的周期相对抖动，例如 ``0.1`` 表示允许 10%。

    Returns:
        当前间隔内估算缺失的帧数。只要超过阈值，最少返回 1。

    Notes:
        本函数假设周期采样；事件驱动或主动降频 topic 不应使用该方法。
    """
    # 回退和重复时间戳不具有正向周期意义，由其他算子单独报告。
    if delta_ns <= 0:
        return 0
    expected_period_ns = 1_000_000_000 / expected_rate_hz
    # 容差只用于触发判定，不用于改变后续跨周期数量估算。
    if delta_ns <= expected_period_ns * (1 + tolerance_ratio):
        return 0
    # floor(x + 0.5) 实现非负数 half-up；减 1 是扣除已收到的当前帧。
    return max(math.floor(delta_ns / expected_period_ns + 0.5) - 1, 1)


def classify_sequence_delta(previous: int, current: int) -> tuple[str, int]:
    """分析 uint32 sequence 差值，兼容最大值到 0 的正常回绕。

    返回 ``(classification, lost_frames)``。大于等于半个 uint32 空间的反向距离
    视为 sequence 重置，不能用于精确丢帧计数。

    模运算让 ``0xFFFFFFFF -> 0`` 得到前向距离 1，从而识别为正常回绕。半空间
    规则用于消除方向歧义：小于 ``2^31`` 的模差解释为向前，大差值解释为重置。
    """
    # & 0xFFFFFFFF 等价于 uint32 模 2^32 运算，且不依赖 NumPy 溢出行为。
    forward = (current - previous) & 0xFFFFFFFF
    if forward == 0:
        return "unchanged", 0
    if forward == 1:
        return "forward", 0
    if forward < 0x80000000:
        # 前向距离包含当前已收到帧，因此实际缺帧数为 distance - 1。
        return "gap", forward - 1
    # 一旦观察到重置，上层应停用该 topic 的 sequence 精确计数并尝试时间法降级。
    return "reset", 0


def build_topic_frame_loss_report(
    state: dict,
    expected_rate_hz: float | None,
    max_frame_loss_ratio: float,
) -> dict:
    """从 topic 扫描状态生成丢帧来源、数量、比例和判定结果。

    sequence 只有在“至少变化一次且没有重置”时可用。若不可用但存在期望频率，
    选择时间戳估算；否则 ``source=None`` 且 ``checkable=False``。报告仍同时保留
    两类原始计数，便于诊断为何发生降级。
    """
    # 恒定 sequence 在部分 ROS2 写入链路中是合法现象，不能拿它证明没有丢帧。
    sequence_available = state["sequence_change_count"] > 0
    sequence_usable = sequence_available and state["sequence_reset_count"] == 0
    rate_available = expected_rate_hz is not None
    source = "sequence" if sequence_usable else "timestamp" if rate_available else None
    lost_frames = (
        state["sequence_lost_frames"]
        if sequence_usable
        else state["timestamp_lost_frames"]
        if rate_available
        else 0
    )
    # 分母使用估算应到帧数 received + lost；无估算缺帧时直接返回精确 0.0。
    ratio = lost_frames / (state["message_count"] + lost_frames) if lost_frames else 0.0
    checkable = source is not None
    # 不可检测不在此函数内判失败；上层可依据业务策略单独要求每个关键 topic 可检测。
    valid = not checkable or ratio <= max_frame_loss_ratio
    return {
        "checkable": checkable,
        "source": source,
        "expected_rate_hz": expected_rate_hz,
        "estimated_lost_frames": lost_frames,
        "loss_ratio": round(ratio, 9),
        "valid": valid,
        "timestamp_estimated_lost_frames": state["timestamp_lost_frames"],
        "timestamp_gap_count": state["frame_gap_count"],
        "timestamp_gap_examples": state["frame_gap_examples"],
        "sequence_estimated_lost_frames": state["sequence_lost_frames"],
        "sequence_available": sequence_available,
        "sequence_usable": sequence_usable,
        "sequence_gap_count": state["sequence_gap_count"],
        "sequence_gap_examples": state["sequence_gap_examples"],
        "sequence_reset_count": state["sequence_reset_count"],
    }


def build_file_frame_loss_report(topic_reports: list[dict]) -> dict:
    """聚合可检测 topic 的实收帧数、估算丢帧数和总体丢帧率。

    不可检测 topic 不进入分子和分母，避免把未知状态稀释成较低丢帧率。文件级
    ``valid`` 要求所有可检测 topic 均通过各自阈值；若没有可检测 topic，该字段
    按空集合全真语义为 ``True``，调用方应结合 ``checkable_topic_count`` 决策。
    """
    # topic_reports 的 message_count 位于外层，frame_loss 保存检测结果。
    checked = [item for item in topic_reports if item["frame_loss"]["checkable"]]
    lost = sum(item["frame_loss"]["estimated_lost_frames"] for item in checked)
    received = sum(item["message_count"] for item in checked)
    ratio = lost / (received + lost) if lost else 0.0
    return {
        "checkable_topic_count": len(checked),
        "estimated_lost_frames": lost,
        "received_frames": received,
        "loss_ratio": round(ratio, 9),
        "valid": all(item["frame_loss"]["valid"] for item in checked),
    }


def parse_expected_rates(values: Iterable[str]) -> dict[str, float]:
    """解析重复的 ``TOPIC=HZ`` 参数。

    从右侧分割允许 topic 名中理论上出现 ``=``；重复 topic 被拒绝而不是后值覆盖
    前值，避免命令行配置顺序导致静默变化。频率必须是正有限浮点数。
    """
    rates = {}
    for value in values:
        # 缺少分隔符时无法区分 topic 和频率，立即给出包含原值的错误。
        if "=" not in value:
            raise ValueError(f"期望频率必须使用 TOPIC=HZ 格式: {value}")
        topic, raw_rate = value.rsplit("=", 1)
        topic = topic.strip()
        # 显式拒绝重复配置，保证一个 topic 只有一个可审计的期望频率。
        if not topic or topic in rates:
            raise ValueError(f"topic 为空或重复配置: {topic!r}")
        try:
            rate = float(raw_rate)
        except ValueError as exc:
            raise ValueError(f"topic {topic} 的频率不是数值: {raw_rate}") from exc
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"topic {topic} 的频率必须是正有限数值")
        # 统一保存为 float，后续周期计算不会受整数除法或字符串格式影响。
        rates[topic] = rate
    return rates
