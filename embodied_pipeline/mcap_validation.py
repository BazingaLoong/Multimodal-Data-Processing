"""ROS2 MCAP 时间戳回退与有效时长检测。

本模块校验 MCAP chunk/data-section CRC，并读取消息记录的 ``log_time``、
``publish_time`` 与 channel sequence。它不会反序列化 ROS2 CDR 消息，因此也
不会读取消息载荷中的 ``header.stamp``。

算法有三个关键约束：

1. 必须按消息在 MCAP 中的物理记录顺序扫描，不能先按时间排序，否则回退会被掩盖；
2. 不同 topic 的采样频率和到达延迟不同，因此只在同一 topic 内比较相邻时间戳；
3. 有效时长只累计 ``0 < delta <= max_gap`` 的相邻区间。回退、重复时间戳和
   超长 gap 均不贡献时长，其中回退和超长 gap 还会切分连续片段。

扫描过程只为每个 topic 保存常量级统计状态。异常事件样例受
``max_event_examples`` 限制，因此内存不会随 MCAP 消息总数线性增长。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

from .algorithms.crc_validation import (
    build_crc_report,
    iter_crc_validated_messages,
    new_crc_scan_stats,
)
from .algorithms.effective_duration import (
    add_effective_interval,
    duration_thresholds_ns,
    finalize_duration,
    seconds,
    split_segment,
)
from .algorithms.frame_loss import (
    build_file_frame_loss_report,
    build_topic_frame_loss_report,
    classify_sequence_delta,
    estimate_timestamp_loss,
    parse_expected_rates,
    validate_frame_loss_options,
)
from .algorithms.timestamp_rollback import classify_timestamp_delta, validate_rollback_options
from .algorithms.topic_integrity import build_topic_integrity_report


def analyze_timestamps(
    records: Iterable[tuple[str, int] | tuple[str, int, int]],
    *,
    min_duration_sec: float = 1.0,
    max_gap_sec: float = 1.0,
    rollback_tolerance_ns: int = 0,
    min_messages: int = 2,
    fail_on_rollback: bool = True,
    required_topics: Iterable[str] = (),
    max_event_examples: int = 100,
    expected_rates_hz: dict[str, float] | None = None,
    frame_gap_tolerance_ratio: float = 0.5,
    max_frame_loss_ratio: float = 0.0,
) -> dict:
    """按采集顺序分析逐 topic 时间戳，返回文件级和 topic 级质检报告。

    参数：
        records:
            ``(topic, timestamp_ns)`` 或 ``(topic, timestamp_ns, sequence)``
            迭代器。输入顺序必须保持 MCAP 中的物理消息顺序。
        min_duration_sec:
            最小有效时长。没有显式指定关键 topic 时，用有效时长最长的 topic
            代表文件覆盖时长；指定关键 topic 后，每个关键 topic 都必须达标。
        max_gap_sec:
            允许计入有效时长的最大正向相邻间隔。大于该值表示中断或停录，
            该间隔不计时，并开始一个新的连续片段。
        rollback_tolerance_ns:
            允许的微小负向抖动。绝对值不超过容差的负增量记为
            ``minor_backtrack``，不判作回退，但仍切分片段且不计入有效时长。
        min_messages:
            文件以及显式关键 topic 所需的最少消息数。
        fail_on_rollback:
            为真时，任一检测到的时间戳回退都会使相应检查失败；为假时仍报告
            回退事件，但不因回退本身判定无效。
        required_topics:
            必须存在且分别满足最少消息数、最小时长的关键 topic。
        max_event_examples:
            每个 topic 最多保留多少条回退和 gap 事件详情。事件总数始终完整统计。
        expected_rates_hz:
            topic 到期望采样率 Hz 的映射。sequence 不可用时，据此用时间间隔估算
            丢帧；未配置且 sequence 恒定的 topic 只报告“不可检测”。
        frame_gap_tolerance_ratio:
            相邻间隔超过 ``周期 × (1 + 容差比例)`` 才判为疑似丢帧，吸收正常抖动。
        max_frame_loss_ratio:
            最大允许丢帧率，定义为 ``估算丢帧数 / (实收帧数 + 估算丢帧数)``。

    返回：
        可 JSON 序列化的字典。``valid`` 是所有文件级 ``checks`` 的逻辑与；
        ``topics`` 保存逐 topic 指标和有限数量的异常样例。

    有效时长定义：
        对同一 topic 的物理相邻消息计算 ``delta = current - previous``，仅累计
        ``0 < delta <= max_gap``。文件级有效时长取所有 topic 有效时长的最大值，
        避免多个同步 topic 的重叠时间被重复相加。
    """
    # 在换算为纳秒前拒绝 NaN/Inf，避免生成不可比较的阈值或非标准 JSON。
    expected_rates_hz = expected_rates_hz or {}
    min_duration_ns, max_gap_ns = duration_thresholds_ns(min_duration_sec, max_gap_sec)
    validate_rollback_options(rollback_tolerance_ns)
    validate_frame_loss_options(expected_rates_hz, frame_gap_tolerance_ratio, max_frame_loss_ratio)
    if min_messages < 1 or max_event_examples < 0:
        raise ValueError("最少消息数必须 >= 1，事件样例上限必须 >= 0")

    # topics 保存流式扫描状态；每个 topic 只保留累计量、上一时间戳和有限事件样例。
    topics: dict[str, dict] = {}
    total_messages = 0
    global_min: int | None = None
    global_max: int | None = None

    # enumerate 的索引是“本次扫描中的消息序号”。若调用方筛选了 topic，它不是
    # 原文件全部消息的序号，因此报告字段明确命名为 scan_index。
    for scan_index, record in enumerate(records):
        if len(record) == 2:
            topic, timestamp_ns = record
            sequence = None
        elif len(record) == 3:
            topic, timestamp_ns, sequence = record
        else:
            raise ValueError(f"第 {scan_index} 条记录必须包含 topic、时间戳和可选 sequence")
        if not isinstance(topic, str) or not topic:
            raise ValueError(f"第 {scan_index} 条记录的 topic 无效")
        if not isinstance(timestamp_ns, int) or timestamp_ns < 0:
            raise ValueError(f"第 {scan_index} 条记录的时间戳必须是非负整数纳秒")
        if sequence is not None and (not isinstance(sequence, int) or not 0 <= sequence <= 0xFFFFFFFF):
            raise ValueError(f"第 {scan_index} 条记录的 sequence 必须是 uint32")

        # 全局 min/max 只用于展示原始时间范围，不参与有效时长判定。
        total_messages += 1
        global_min = timestamp_ns if global_min is None else min(global_min, timestamp_ns)
        global_max = timestamp_ns if global_max is None else max(global_max, timestamp_ns)

        # 第一次遇到 topic 时，以首条消息初始化状态。单消息 topic 的原始时长和
        # 有效时长都为 0，segment_count 为 1。
        state = topics.setdefault(
            topic,
            {
                "message_count": 0,
                "first_timestamp_ns": timestamp_ns,
                "last_timestamp_ns": timestamp_ns,
                "min_timestamp_ns": timestamp_ns,
                "max_timestamp_ns": timestamp_ns,
                "previous_timestamp_ns": None,
                "previous_sequence": None,
                "effective_duration_ns": 0,
                "current_segment_duration_ns": 0,
                "longest_continuous_duration_ns": 0,
                "segment_count": 1,
                "rollback_count": 0,
                "minor_backtrack_count": 0,
                "duplicate_count": 0,
                "gap_count": 0,
                "rollback_examples": [],
                "gap_examples": [],
                "timestamp_lost_frames": 0,
                "frame_gap_count": 0,
                "frame_gap_examples": [],
                "sequence_lost_frames": 0,
                "sequence_gap_count": 0,
                "sequence_gap_examples": [],
                "sequence_change_count": 0,
                "sequence_reset_count": 0,
            },
        )
        state["message_count"] += 1
        topic_index = state["message_count"] - 1
        previous = state["previous_timestamp_ns"]

        if previous is not None:
            delta_ns = timestamp_ns - previous
            # 事件同时记录全局扫描位置和 topic 内位置，便于回查原始消息序列。
            event = {
                "scan_index": scan_index,
                "topic_index": topic_index,
                "previous_timestamp_ns": previous,
                "timestamp_ns": timestamp_ns,
                "delta_ns": delta_ns,
            }
            timestamp_class = classify_timestamp_delta(delta_ns, rollback_tolerance_ns)
            # 回退分类由独立算子完成；编排层只负责累计计数和保留事件样例。
            if timestamp_class == "rollback":
                state["rollback_count"] += 1
                split_segment(state)
                if len(state["rollback_examples"]) < max_event_examples:
                    state["rollback_examples"].append(event)
            elif timestamp_class == "minor_backtrack":
                state["minor_backtrack_count"] += 1
                split_segment(state)
            elif timestamp_class == "duplicate":
                state["duplicate_count"] += 1
            else:
                duration_class = add_effective_interval(state, delta_ns, max_gap_ns)
                if duration_class == "gap":
                    state["gap_count"] += 1
                    if len(state["gap_examples"]) < max_event_examples:
                        state["gap_examples"].append(event)

            # 期望频率检测只处理正向时间。回退和重复不属于“漏掉若干周期”的模型。
            expected_rate = expected_rates_hz.get(topic)
            if expected_rate is not None and delta_ns > 0:
                lost = estimate_timestamp_loss(delta_ns, expected_rate, frame_gap_tolerance_ratio)
                if lost:
                    state["timestamp_lost_frames"] += lost
                    state["frame_gap_count"] += 1
                    if len(state["frame_gap_examples"]) < max_event_examples:
                        state["frame_gap_examples"].append({**event, "estimated_lost_frames": lost})

        # MCAP sequence 是 uint32，使用模运算兼容 0xFFFFFFFF→0 的正常回绕。
        previous_sequence = state["previous_sequence"]
        if sequence is not None and previous_sequence is not None:
            sequence_class, lost = classify_sequence_delta(previous_sequence, sequence)
            if sequence_class != "unchanged":
                state["sequence_change_count"] += 1
            if sequence_class == "gap":
                state["sequence_lost_frames"] += lost
                state["sequence_gap_count"] += 1
                if len(state["sequence_gap_examples"]) < max_event_examples:
                    state["sequence_gap_examples"].append(
                        {
                            "scan_index": scan_index,
                            "topic_index": topic_index,
                            "previous_sequence": previous_sequence,
                            "sequence": sequence,
                            "estimated_lost_frames": lost,
                        }
                    )
            elif sequence_class == "reset":
                state["sequence_reset_count"] += 1

        # previous 始终保存物理序列中的上一条消息，而不是历史最大时间戳；这样
        # 回退后的新时钟段可以继续正常累计。
        state["previous_timestamp_ns"] = timestamp_ns
        state["previous_sequence"] = sequence
        state["last_timestamp_ns"] = timestamp_ns
        state["min_timestamp_ns"] = min(state["min_timestamp_ns"], timestamp_ns)
        state["max_timestamp_ns"] = max(state["max_timestamp_ns"], timestamp_ns)

    # 流结束后，当前片段尚未经过 split_segment，需要在生成报告前结算一次。
    topic_reports = {}
    for topic, state in topics.items():
        finalize_duration(state)
        # topic.valid 便于单独诊断。未显式指定 topic 时，稀疏的一次性 topic
        # 即使自身不达标，也不会自动拖垮整个文件的时长判定。
        frame_loss = build_topic_frame_loss_report(
            state, expected_rates_hz.get(topic), max_frame_loss_ratio
        )
        topic_checks = {
            "min_messages": state["message_count"] >= min_messages,
            "min_effective_duration": state["effective_duration_ns"] >= min_duration_ns,
            "no_timestamp_rollback": not fail_on_rollback or state["rollback_count"] == 0,
            "frame_loss_within_limit": frame_loss["valid"],
        }
        topic_reports[topic] = {
            "valid": all(topic_checks.values()),
            "checks": topic_checks,
            "message_count": state["message_count"],
            "first_timestamp_ns": state["first_timestamp_ns"],
            "last_timestamp_ns": state["last_timestamp_ns"],
            "min_timestamp_ns": state["min_timestamp_ns"],
            "max_timestamp_ns": state["max_timestamp_ns"],
            "raw_span_sec": seconds(state["max_timestamp_ns"] - state["min_timestamp_ns"]),
            "effective_duration_sec": seconds(state["effective_duration_ns"]),
            "longest_continuous_duration_sec": seconds(state["longest_continuous_duration_ns"]),
            "segment_count": state["segment_count"],
            "rollback_count": state["rollback_count"],
            "minor_backtrack_count": state["minor_backtrack_count"],
            "duplicate_count": state["duplicate_count"],
            "gap_count": state["gap_count"],
            "rollback_examples": state["rollback_examples"],
            "gap_examples": state["gap_examples"],
            "frame_loss": frame_loss,
        }

    # 多个 topic 往往覆盖同一段采集时间，不能把它们的时长相加。最长 topic
    # 通常是主相机、关节状态等连续流，可作为文件采集覆盖时长的保守代表。
    duration_topic = max(topic_reports, key=lambda name: topic_reports[name]["effective_duration_sec"], default=None)
    effective_duration_ns = topics[duration_topic]["effective_duration_ns"] if duration_topic else 0
    rollback_count = sum(item["rollback_count"] for item in topic_reports.values())
    # required_topics 只包含调用方明确声明的关键流。缺失、消息不足或时长不足
    # 都会反映到文件级 checks；空集合上的 all() 为真，符合“未指定则不约束”。
    requested = set(required_topics) | set(expected_rates_hz)
    missing_topics = sorted(requested - topics.keys())
    required_reports = [topic_reports[topic] for topic in requested if topic in topic_reports]
    frame_loss_scope = required_reports or list(topic_reports.values())
    file_frame_loss = build_file_frame_loss_report(frame_loss_scope)
    checks = {
        "min_messages": total_messages >= min_messages,
        "min_effective_duration": effective_duration_ns >= min_duration_ns,
        "required_topics_present": not missing_topics,
        "required_topics_min_messages": all(
            item["checks"]["min_messages"] for item in required_reports
        ),
        "required_topics_min_effective_duration": all(
            item["checks"]["min_effective_duration"] for item in required_reports
        ),
        "frame_loss_within_limit": all(
            item["checks"]["frame_loss_within_limit"] for item in frame_loss_scope
        ),
        "no_timestamp_rollback": not fail_on_rollback or rollback_count == 0,
    }
    # 报告保留 raw_span 与 effective_duration：前者便于看名义时间范围，后者才是
    # 排除回退和中断后的有效覆盖时长，不能混作同一指标使用。
    return {
        "valid": all(checks.values()),
        "checks": checks,
        "message_count": total_messages,
        "topic_count": len(topic_reports),
        "raw_span_sec": seconds(global_max - global_min) if global_min is not None and global_max is not None else 0.0,
        "effective_duration_sec": seconds(effective_duration_ns),
        "duration_source_topic": duration_topic,
        "rollback_count": rollback_count,
        "frame_loss": file_frame_loss,
        "missing_topics": missing_topics,
        "parameters": {
            "min_duration_sec": min_duration_sec,
            "max_gap_sec": max_gap_sec,
            "rollback_tolerance_ns": rollback_tolerance_ns,
            "min_messages": min_messages,
            "fail_on_rollback": fail_on_rollback,
            "expected_rates_hz": expected_rates_hz,
            "frame_gap_tolerance_ratio": frame_gap_tolerance_ratio,
            "max_frame_loss_ratio": max_frame_loss_ratio,
        },
        "topics": topic_reports,
    }


def validate_mcap(
    path: str | Path,
    *,
    timestamp_source: str = "log_time",
    topics: Iterable[str] = (),
    expected_topics: Iterable[str] = (),
    strict_topics: bool = False,
    require_crc: bool = True,
    **analysis_options,
) -> dict:
    """校验 MCAP CRC、topic 完整性，并生成时间戳与丢帧报告。

    ``timestamp_source`` 只允许选择 MCAP Message 记录自带的 ``log_time`` 或
    ``publish_time``。前者通常表示消息写入/接收时间，后者表示发布侧时间；具体
    来源仍取决于 rosbag2 MCAP 写入插件。两者都不等价于 ROS 消息载荷中的
    ``header.stamp``。

    ``topics`` 是分析过滤器并沿用旧接口的关键 topic 语义；``expected_topics`` 是
    完整性基线。期望 topic 缺失或无消息时失败；``strict_topics=True`` 时，MCAP
    中出现未列入期望集合的 topic 也会失败。

    CRC 使用官方 ``StreamReader`` 顺序校验 chunk CRC 与 DataEnd 数据段 CRC。
    ``require_crc=True`` 时，文件没有写入任何可覆盖消息数据的 CRC 也会判失败，
    因为“没有校验失败”不等于“数据已经受 CRC 保护”。
    """
    if timestamp_source not in {"log_time", "publish_time"}:
        raise ValueError("timestamp_source 只能是 log_time 或 publish_time")
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"MCAP 文件不存在: {source}")

    # 延迟导入使纯算法单元测试不依赖 MCAP I/O；实际读文件时仍会给出明确错误。
    try:
        from mcap.stream_reader import CRCValidationError
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("缺少 mcap 依赖，请执行: python -m pip install mcap") from exc

    expected_rates_hz = analysis_options.get("expected_rates_hz") or {}
    # dict 保序去重，避免重复参数造成多余过滤项，同时保持用户输入顺序。
    selected_topics = tuple(dict.fromkeys(topics))
    expected = set(expected_topics) | set(selected_topics) | set(expected_rates_hz)
    scan_topics = set(selected_topics) | set(expected_topics) | set(expected_rates_hz)
    # 未给 --topic 时扫描全部消息；给出过滤器时，仍补入完整性和丢帧配置涉及的 topic。
    topic_filter = scan_topics if selected_topics else None
    scan_stats = new_crc_scan_stats()

    try:
        messages = iter_crc_validated_messages(source, timestamp_source, topic_filter, scan_stats)
        report = analyze_timestamps(messages, required_topics=expected, **analysis_options)
    except CRCValidationError as exc:
        # CRC 失败属于数据质检未通过，不是命令执行故障，因此返回结构化失败报告，
        # 由 CLI 使用退出码 2 表示。损坏点之后的数据不再继续解释。
        return {
            "file": str(source.resolve()),
            "timestamp_source": timestamp_source,
            "valid": False,
            "checks": {"crc": False},
            "crc": build_crc_report(scan_stats, valid=False, error=str(exc), require_crc=require_crc),
        }

    crc = build_crc_report(scan_stats, valid=True, error=None, require_crc=require_crc)
    declared_topics = set(scan_stats["declared_topics"])
    topic_integrity = build_topic_integrity_report(
        expected,
        declared_topics,
        scan_stats["all_message_counts"],
        strict=strict_topics,
    )

    report["checks"]["crc"] = crc["valid"] and (crc["data_protected"] or not require_crc)
    report["checks"]["topic_integrity"] = topic_integrity["valid"]
    report["valid"] = all(report["checks"].values())
    return {
        "file": str(source.resolve()),
        "timestamp_source": timestamp_source,
        "crc": crc,
        "topic_integrity": topic_integrity,
        **report,
    }


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器；参数默认值与 ``analyze_timestamps`` 保持一致。"""
    parser = argparse.ArgumentParser(description="检测 ROS2 MCAP CRC、时间戳、丢帧与 topic 完整性")
    parser.add_argument("mcap", help="待检测的 .mcap 文件")
    parser.add_argument("--timestamp-source", choices=("log_time", "publish_time"), default="log_time")
    parser.add_argument("--topic", action="append", default=[], help="仅检测指定 topic，可重复传入")
    parser.add_argument("--expected-topic", action="append", default=[], help="完整性检查要求存在的 topic")
    parser.add_argument("--strict-topics", action="store_true", help="存在期望集合之外的 topic 时也判失败")
    parser.add_argument("--allow-missing-crc", action="store_true", help="没有可用 CRC 时仅报告，不判失败")
    parser.add_argument(
        "--expected-rate",
        action="append",
        default=[],
        metavar="TOPIC=HZ",
        help="topic 期望频率，可重复传入，如 /camera/image_raw=30",
    )
    parser.add_argument(
        "--frame-gap-tolerance-ratio",
        type=float,
        default=0.5,
        help="丢帧间隔容差比例，默认 0.5，即超过 1.5 个周期才检测",
    )
    parser.add_argument("--max-frame-loss-ratio", type=float, default=0.0, help="最大允许丢帧率，默认 0")
    parser.add_argument("--min-duration-sec", type=float, default=1.0, help="最小有效时长，默认 1 秒")
    parser.add_argument("--max-gap-sec", type=float, default=1.0, help="计入有效时长的最大相邻间隔，默认 1 秒")
    parser.add_argument("--rollback-tolerance-ns", type=int, default=0, help="允许的回退抖动，默认 0 纳秒")
    parser.add_argument("--min-messages", type=int, default=2, help="最少消息总数，默认 2")
    parser.add_argument("--allow-rollback", action="store_true", help="报告回退但不因此判定文件无效")
    parser.add_argument("--max-event-examples", type=int, default=100, help="每 topic 最多保留的事件样例数")
    parser.add_argument("--output", help="JSON 报告路径；不传则输出到标准输出")
    return parser


def main(argv: list[str] | None = None) -> int:
    """执行命令行检测并返回稳定退出码。

    返回码约定：0 表示检测通过；2 表示文件成功读取且检测未通过；1 表示参数、
    文件读取或报告写出发生错误。检测未通过不是程序异常，因此与错误分开编码。
    """
    args = build_parser().parse_args(argv)
    try:
        expected_rates_hz = parse_expected_rates(args.expected_rate)
        report = validate_mcap(
            args.mcap,
            timestamp_source=args.timestamp_source,
            topics=args.topic,
            expected_topics=args.expected_topic,
            strict_topics=args.strict_topics,
            require_crc=not args.allow_missing_crc,
            min_duration_sec=args.min_duration_sec,
            max_gap_sec=args.max_gap_sec,
            rollback_tolerance_ns=args.rollback_tolerance_ns,
            min_messages=args.min_messages,
            fail_on_rollback=not args.allow_rollback,
            max_event_examples=args.max_event_examples,
            expected_rates_hz=expected_rates_hz,
            frame_gap_tolerance_ratio=args.frame_gap_tolerance_ratio,
            max_frame_loss_ratio=args.max_frame_loss_ratio,
        )
        # 无论输出到文件还是 stdout，都使用同一份 UTF-8 友好的格式化 JSON。
        payload = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
        return 0 if report["valid"] else 2
    except Exception as exc:
        # 错误写 stderr，保证 stdout 在管道调用时只包含正常 JSON 报告。
        print(
            json.dumps({"valid": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    # 支持 ``python -m embodied_pipeline.mcap_validation`` 直接运行。
    raise SystemExit(main())
