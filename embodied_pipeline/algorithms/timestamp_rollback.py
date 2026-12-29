"""时间戳回退检测算法。

职责边界
--------
本算子只负责把同一 topic 的相邻时间差分类，不关心 MCAP 文件读取、有效时长
累计、事件聚合或最终 JSON 结构。调用方必须保证输入差值来自 MCAP 的物理记录
顺序，不能先按时间戳排序；排序会把原本需要检测的回退重新排列为单调序列。

分类规则
--------
``delta_ns`` 定义为 ``current_timestamp_ns - previous_timestamp_ns``：

* 小于负容差：正式回退 ``rollback``；
* 位于负容差与零之间：时钟微抖动 ``minor_backtrack``；
* 等于零：重复时间戳 ``duplicate``；
* 大于零：正常前进 ``forward``。

本模块不修复时间戳。除了 ``forward``，其余分类都不应贡献正向有效时长。
"""

from __future__ import annotations


def validate_rollback_options(rollback_tolerance_ns: int) -> None:
    """校验回退容差。

    Args:
        rollback_tolerance_ns: 允许吸收的最大负向时钟抖动，单位纳秒。零表示
            任何负跳变都属于正式回退。

    Raises:
        ValueError: 容差为负。负容差没有明确物理含义，不能通过取绝对值静默修复。
    """
    # 容差描述的是允许区间的宽度，只能是非负值。这里不接受 bool 之外的类型
    # 强校验，是为了保持与 Python 整数比较及现有调用接口兼容。
    if rollback_tolerance_ns < 0:
        raise ValueError("rollback_tolerance_ns 必须 >= 0")


def classify_timestamp_delta(delta_ns: int, rollback_tolerance_ns: int) -> str:
    """将相邻时间差分类为 rollback、minor_backtrack、duplicate 或 forward。

    ``delta < -tolerance`` 是正式回退；容差内负跳变用于吸收硬件时钟微抖动，
    但仍不能作为正向有效时长。零增量单独标记为重复时间戳。

    Args:
        delta_ns: 当前时间戳减去上一时间戳，单位纳秒。
        rollback_tolerance_ns: 正式回退判定的非负容差。调用方应先调用
            :func:`validate_rollback_options` 完成配置校验。

    Returns:
        ``rollback``、``minor_backtrack``、``duplicate`` 或 ``forward`` 之一。

    Notes:
        临界值 ``delta_ns == -rollback_tolerance_ns`` 被归为容差内微回退；只有
        严格小于该值才属于正式回退。这样参数的含义就是“最多允许这么大的抖动”。
    """
    # 按风险从高到低判断，可使每个分支互斥，并让边界规则直接体现在比较符号中。
    if delta_ns < -rollback_tolerance_ns:
        return "rollback"
    # 负差值即使在容差内也不具备正向时长意义，因此保留独立分类供上层审计。
    if delta_ns < 0:
        return "minor_backtrack"
    # 重复时间戳常见于批量发布或时钟量化；它不是回退，但不能增加有效时长。
    if delta_ns == 0:
        return "duplicate"
    # 仅严格正差值能够进入有效时长与按周期丢帧估算。
    return "forward"
