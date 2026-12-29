"""MCAP topic 完整性检测算法。

本算子对三个集合进行确定性比较：任务要求的 ``expected_topics``、MCAP Channel
声明的 ``declared_topics``，以及实际至少收到一条 Message 的 ``present_topics``。
它不读取 MCAP，也不判断消息载荷类型；调用方应把单次物理扫描得到的声明集合和
消息计数传入，避免元数据与消息来自不同文件或不同过滤条件。
"""

from __future__ import annotations

from collections.abc import Mapping


def build_topic_integrity_report(
    expected_topics: set[str],
    declared_topics: set[str],
    message_counts: Mapping[str, int],
    *,
    strict: bool,
) -> dict:
    """报告缺失、空和非预期 topic，并给出完整性结论。

    ``missing`` 以“至少存在一条消息”为标准，因此已声明但零消息的 topic 同时
    出现在 ``missing_topics`` 与 ``empty_topics``。严格模式下，期望集合之外的
    已声明 topic 也会使检查失败。

    Args:
        expected_topics: 当前任务必须具备的 topic 集合。空集合表示不规定固定契约。
        declared_topics: MCAP Channel 记录声明过的 topic 集合。
        message_counts: 逐 topic 的实际 Message 数量；只有计数大于零才算存在。
        strict: 是否把期望集合之外的已声明 topic 也视为失败。

    Returns:
        可直接 JSON 序列化的完整性报告。所有集合都排序，以保证报告和测试稳定。

    Notes:
        非严格模式适合允许诊断 topic 的采集质检；严格模式适合固定 schema 验收。
    """
    # “存在”以真实载荷为准，不能只看 Channel 声明；空 Channel 仍无法供下游使用。
    present_topics = {topic for topic, count in message_counts.items() if count > 0}
    # 期望但没有消息的 topic 是任务级缺失，即使它出现在声明元数据中。
    missing_topics = sorted(expected_topics - present_topics)
    # 没有期望契约时不把所有声明 topic 都标成 unexpected，避免空配置产生噪声。
    unexpected_topics = sorted(declared_topics - expected_topics) if expected_topics else []
    # empty 专门保留“已声明但零消息”的容器异常证据。
    empty_topics = sorted(declared_topics - present_topics)
    # 严格开关只控制额外 topic；任何模式下都不能放过期望 topic 缺失。
    return {
        "valid": not missing_topics and (not strict or not unexpected_topics),
        "strict": strict,
        "expected_topics": sorted(expected_topics),
        "declared_topics": sorted(declared_topics),
        "present_topics": sorted(present_topics),
        "missing_topics": missing_topics,
        "empty_topics": empty_topics,
        "unexpected_topics": unexpected_topics,
        "message_counts": dict(sorted(message_counts.items())),
    }
