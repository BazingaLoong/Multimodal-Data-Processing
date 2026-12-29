"""有效时长与连续片段检测算法。

有效时长定义为所有 ``0 < delta_ns <= max_gap_ns`` 相邻区间之和，而不是简单的
``最后时间戳 - 最早时间戳``。这样可排除采集中断、时间戳回退和重复时间戳。

本模块提供最小状态机原语，不创建状态字典。调用方负责初始化以下整数纳秒字段：
``effective_duration_ns``、``current_segment_duration_ns``、
``longest_continuous_duration_ns`` 和 ``segment_count``。时间戳回退或容差内负跳变
应由上层调用 :func:`split_segment`；超长正向 gap 会由 :func:`add_effective_interval`
自动切段；重复时间戳不增加时长，也不切段。
"""

from __future__ import annotations

import math


def duration_thresholds_ns(min_duration_sec: float, max_gap_sec: float) -> tuple[int, int]:
    """校验秒级阈值并转换为整数纳秒。

    Args:
        min_duration_sec: 最小有效时长，允许为零。
        max_gap_sec: 单个连续区间允许的最大相邻间隔，必须大于零。

    Returns:
        ``(min_duration_ns, max_gap_ns)``，两项均为整数纳秒。

    Raises:
        ValueError: 参数非有限、最小时长为负或最大 gap 非正。

    先统一到整数纳秒可避免对大量区间做浮点秒累计时产生舍入漂移。
    """
    # 显式拒绝 NaN/Inf；否则比较可能静默返回 False 并把非法配置带入后续计算。
    if not math.isfinite(min_duration_sec) or not math.isfinite(max_gap_sec):
        raise ValueError("时长参数必须是有限数值")
    if min_duration_sec < 0 or max_gap_sec <= 0:
        raise ValueError("min_duration_sec 必须 >= 0，max_gap_sec 必须 > 0")
    # round 比直接 int 截断更符合“最近纳秒”的配置语义。
    return round(min_duration_sec * 1_000_000_000), round(max_gap_sec * 1_000_000_000)


def add_effective_interval(state: dict, delta_ns: int, max_gap_ns: int) -> str:
    """更新时长状态并返回 duration、gap 或 ignored。

    调用方应先完成时间戳回退分类。本函数对负数和零返回 ``ignored``；对超长
    正向间隔切段并返回 ``gap``；只有有效正向区间才累加总时长与当前片段时长。

    Args:
        state: 由调用方持有的可变累计状态。函数会原地更新该字典。
        delta_ns: 相邻消息时间差，单位纳秒。
        max_gap_ns: 可计入连续有效时长的最大正向间隔。

    Returns:
        ``ignored``、``gap`` 或 ``duration``，可直接用于上层计数和事件报告。
    """
    # 非正区间不存在可累计的正向时间；切段策略由上层依据回退类别决定。
    if delta_ns <= 0:
        return "ignored"
    # gap 本身不属于有效采集时间，只用于关闭前一个连续片段。
    if delta_ns > max_gap_ns:
        split_segment(state)
        return "gap"
    # 一个有效区间同时贡献“全局累计时长”和“当前连续片段时长”。
    state["effective_duration_ns"] += delta_ns
    state["current_segment_duration_ns"] += delta_ns
    return "duration"


def split_segment(state: dict) -> None:
    """结算当前连续片段，更新最长连续时长，并开启空的新片段。

    ``state`` 会被原地修改。即使当前片段时长为零也会增加 ``segment_count``，
    因为该字段记录的是上层观察到的切分边界次数，而非非空片段数量。
    """
    # 先计数再清空，使报告能保留连续发生的回退/gap 边界。
    state["segment_count"] += 1
    state["longest_continuous_duration_ns"] = max(
        state["longest_continuous_duration_ns"], state["current_segment_duration_ns"]
    )
    state["current_segment_duration_ns"] = 0


def finalize_duration(state: dict) -> None:
    """流结束时结算尚未通过 :func:`split_segment` 关闭的最后一个片段。

    本函数只更新最长连续时长，不增加 ``segment_count``，以保持原有状态字段语义。
    每个 topic 扫描完成后应且只应调用一次。
    """
    # 最后一个片段没有后继 gap 触发 split，因此需要在流尾显式参与最大值计算。
    state["longest_continuous_duration_ns"] = max(
        state["longest_continuous_duration_ns"], state["current_segment_duration_ns"]
    )


def seconds(nanoseconds: int) -> float:
    """把整数纳秒转换为最多九位小数的秒。

    九位小数与纳秒分辨率一致；该函数用于人类可读报告，不应用其浮点返回值继续
    做区间累计或阈值判定。
    """
    return round(nanoseconds / 1_000_000_000, 9)
