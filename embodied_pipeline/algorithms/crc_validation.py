"""MCAP 消息数据 CRC 校验算法。

校验范围包括每个 Chunk 的 ``uncompressed_crc`` 和 DataEnd 的
``data_section_crc``。Footer 中的 summary CRC 只保护摘要索引，不属于消息 payload
保护范围，因此不计入 ``data_protected``。

实现采用一次物理扫描：扫描过程中同时验证 CRC、收集 Channel 声明、统计全部
topic 消息数，并把筛选后的 ``(topic, timestamp, sequence)`` 流式交给其他检测
算子。这样不会为了每项检查反复解压大文件，也不会在内存中缓存消息 payload。
CRC 不匹配、Chunk 解压失败或消息引用未知 Channel 都作为结构完整性错误抛出。
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Iterator


def new_crc_scan_stats() -> dict:
    """创建 MCAP 单次物理扫描所需的可变统计容器。

    Returns:
        新的独立字典。集合和 :class:`collections.Counter` 每次重新创建，调用方可
        安全地为每个文件持有一个实例，不会在多文件扫描之间共享可变状态。

    字段含义：``chunk_count`` 是全部 Chunk 数；``chunk_crc_count`` 是携带非零
    CRC 的 Chunk 数；``data_section_crc_present`` 表示 DataEnd 是否提供非零 CRC；
    其余两项分别用于 topic 完整性与消息计数报告。
    """
    return {
        "chunk_count": 0,
        "chunk_crc_count": 0,
        "data_section_crc_present": False,
        "declared_topics": set(),
        "all_message_counts": Counter(),
    }


def iter_crc_validated_messages(
    source: Path,
    timestamp_source: str,
    topic_filter: set[str] | None,
    stats: dict,
) -> Iterator[tuple[str, int, int]]:
    """按物理顺序验证 CRC，并流式产出 ``topic/time/sequence`` 三元组。

    ``emit_chunks=True`` 用于观察 Chunk 是否携带 CRC；随后显式调用
    ``breakup_chunk(validate_crc=True)`` 完成解压与校验。StreamReader 同时校验
    DataEnd 数据段 CRC。任何 CRC 不匹配都会在消息进入其他算子前抛出异常。

    Args:
        source: 待扫描 MCAP 文件路径。
        timestamp_source: Message 上的时间字段名，通常为 ``log_time`` 或
            ``publish_time``；合法值由上层 CLI/配置层约束。
        topic_filter: 需要产出给下游的 topic 集合；``None`` 表示全部产出。过滤
            不影响 ``declared_topics`` 和 ``all_message_counts`` 的全文件统计。
        stats: :func:`new_crc_scan_stats` 创建的可变状态，扫描期间原地更新。

    Yields:
        ``(topic, timestamp_ns, sequence)``。消息 payload 不向下游暴露，降低内存占用。

    Raises:
        McapError: CRC 不匹配、消息引用未声明 Channel 或底层 MCAP 结构非法。
        AttributeError: ``timestamp_source`` 不是 Message 支持的字段；上层应提前校验。
    """
    from mcap.exceptions import McapError
    from mcap.records import Channel, Chunk, DataEnd, Message
    from mcap.stream_reader import StreamReader, breakup_chunk

    # MCAP Message 只保存 channel_id，必须按物理记录顺序维护映射才能恢复 topic。
    channels = {}
    with source.open("rb") as stream:
        # 外层 reader 验证未压缩记录及 DataEnd CRC；emit_chunks 保留 Chunk 元信息，
        # 使我们既能统计 CRC 覆盖率，也能显式控制 Chunk 的解压与内部记录遍历。
        reader = StreamReader(stream, emit_chunks=True, validate_crcs=True)
        for outer_record in reader.records:
            if isinstance(outer_record, Chunk):
                stats["chunk_count"] += 1
                # MCAP 约定 CRC=0 表示写入端未计算，而不是“CRC 值恰好为零”。
                if outer_record.uncompressed_crc != 0:
                    stats["chunk_crc_count"] += 1
                # 必须先完成 CRC 验证，再把 Chunk 内消息交给后续算子。
                records = breakup_chunk(outer_record, validate_crc=True)
            else:
                # 非 Chunk 记录包装为单元素序列，统一使用下方内部循环处理。
                records = (outer_record,)
                if isinstance(outer_record, DataEnd):
                    stats["data_section_crc_present"] = outer_record.data_section_crc != 0

            for record in records:
                if isinstance(record, Channel):
                    # 后出现同 id Channel 时遵循 reader 提供的最新声明；正常 MCAP 中
                    # channel id 应唯一，底层库负责更基础的格式合法性检查。
                    channels[record.id] = record
                    stats["declared_topics"].add(record.topic)
                elif isinstance(record, Message):
                    # 未声明引用无法可靠确定 topic，继续扫描会污染所有 topic 级统计。
                    if record.channel_id not in channels:
                        raise McapError(f"消息引用了未声明的 channel: {record.channel_id}")
                    topic = channels[record.channel_id].topic
                    # 计数始终覆盖全文件，保证 topic 完整性不受下游筛选条件影响。
                    stats["all_message_counts"][topic] += 1
                    if topic_filter is None or topic in topic_filter:
                        # 转成 Python int，避免第三方整数类型影响 JSON 序列化和算术。
                        yield topic, int(getattr(record, timestamp_source)), int(record.sequence)


def build_crc_report(stats: dict, *, valid: bool, error: str | None, require_crc: bool) -> dict:
    """把底层 CRC 计数转换为稳定、可解释的报告结构。

    Args:
        stats: 已完成或中途失败的扫描统计。
        valid: 底层扫描是否未发现 CRC/结构错误。是否要求 CRC 由上层结合
            ``require_crc`` 与 ``data_protected`` 生成最终文件结论。
        error: 失败原因；成功时为 ``None``。
        require_crc: 报告中保留的策略配置，便于审计为什么无 CRC 文件被接受或拒绝。

    Returns:
        包含覆盖等级、Chunk 数、保护状态和错误信息的稳定字典。
    """
    # 只有至少存在一个 Chunk 且每个 Chunk 都有 CRC，才能声称 all_chunks 覆盖。
    chunks_fully_protected = (
        stats["chunk_count"] > 0 and stats["chunk_crc_count"] == stats["chunk_count"]
    )
    # DataEnd CRC 覆盖整个数据段；否则只有全部 Chunk 都带 CRC 才算 payload 受保护。
    data_protected = stats["data_section_crc_present"] or chunks_fully_protected
    # 按保护范围从强到弱选择唯一标签，便于监控系统聚合统计。
    if stats["data_section_crc_present"]:
        coverage = "data_section"
    elif chunks_fully_protected:
        coverage = "all_chunks"
    elif stats["chunk_crc_count"]:
        coverage = "partial_chunks"
    else:
        coverage = "none"
    # valid 与 data_protected 分开报告：前者回答“已有校验是否通过”，后者回答
    # “文件是否实际存在完整保护”。上层可据 require_crc 制定不同接纳策略。
    return {
        "valid": valid,
        "required": require_crc,
        "data_protected": data_protected,
        "coverage": coverage,
        "chunk_count": stats["chunk_count"],
        "chunks_with_crc": stats["chunk_crc_count"],
        "data_section_crc_present": stats["data_section_crc_present"],
        "error": error,
    }
