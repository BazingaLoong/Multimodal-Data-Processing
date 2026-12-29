"""标注前多模态时间戳对齐与语义化重采样算法。

算法以必需模态有效时间范围的交集建立目标时间轴。能估计采样率时选择最低频率，
否则回退到 30 Hz。不同信号按语义使用线性插值、四元数 SLERP、零阶保持或最近
邻匹配，并始终禁止外推。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


SUPPORTED_SIGNAL_TYPES = {
    "continuous",
    "joint_position",
    "quaternion",
    "action",
    "discrete",
    "image",
    "pointcloud",
}


def _map_clock(timestamps_ns: np.ndarray, scale: float, offset_ns: int) -> np.ndarray:
    """将设备时钟线性映射到参考时钟，并降低大整数转浮点造成的精度损失。"""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("clock_scale 必须是正有限数值")
    if not isinstance(offset_ns, int):
        raise ValueError("clock_offset_ns 必须是整数纳秒")
    if scale == 1.0:
        mapped = timestamps_ns + np.int64(offset_ns)
    else:
        # 只对相对首时间戳的较小差值执行浮点缩放，避免 Unix 纳秒时间戳直接
        # 转 float64 后丢失低位精度。
        anchor = int(timestamps_ns[0])
        relative = timestamps_ns - anchor
        mapped = np.rint(relative.astype(np.float64) * scale).astype(np.int64)
        mapped += np.int64(anchor + offset_ns)
    if np.any(mapped < 0) or (len(mapped) > 1 and np.any(np.diff(mapped) <= 0)):
        raise ValueError("时钟映射后的时间戳必须非负且严格递增")
    return mapped


def _estimate_rate_hz(timestamps_ns: np.ndarray) -> float | None:
    """使用相邻间隔中位数稳健估计采样率；单样本流无法估计。"""
    if len(timestamps_ns) < 2:
        return None
    median_delta = float(np.median(np.diff(timestamps_ns)))
    return 1e9 / median_delta if median_delta > 0 else None


def _slerp(left: np.ndarray, right: np.ndarray, fraction: float) -> np.ndarray:
    """对 xyzw 四元数执行最短路径球面线性插值并重新单位化。"""
    left = left / np.linalg.norm(left)
    right = right / np.linalg.norm(right)
    dot = float(np.dot(left, right))
    if dot < 0:
        right = -right
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        result = left + fraction * (right - left)
        return result / np.linalg.norm(result)
    angle = float(np.arccos(dot))
    sin_angle = float(np.sin(angle))
    result = np.sin((1.0 - fraction) * angle) / sin_angle * left
    result += np.sin(fraction * angle) / sin_angle * right
    return result / np.linalg.norm(result)


def _validate_stream(name: str, stream: Mapping[str, Any]) -> dict[str, Any]:
    """校验单个流并完成时钟映射及连续关节/四元数预处理。"""
    if "timestamps_ns" not in stream or "values" not in stream:
        raise ValueError(f"流 {name} 必须包含 timestamps_ns 和 values")
    timestamps = np.asarray(stream["timestamps_ns"])
    if timestamps.ndim != 1 or not np.issubdtype(timestamps.dtype, np.integer):
        raise ValueError(f"流 {name} 的 timestamps_ns 必须是一维整数数组")
    timestamps = timestamps.astype(np.int64, copy=False)
    if len(timestamps) == 0:
        raise ValueError(f"流 {name} 不能为空")
    if np.any(timestamps < 0) or (len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0)):
        raise ValueError(f"流 {name} 的原始时间戳必须非负且严格递增")

    values = np.asarray(stream["values"])
    if values.shape[0] != len(timestamps):
        raise ValueError(f"流 {name} 的 values 第一维必须与时间戳等长")
    signal_type = str(stream.get("signal_type", "continuous"))
    if signal_type not in SUPPORTED_SIGNAL_TYPES:
        raise ValueError(f"流 {name} 的 signal_type 不受支持: {signal_type}")
    if signal_type not in {"image", "pointcloud", "discrete"}:
        try:
            values = values.astype(np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"流 {name} 的连续数值无法转换为浮点数") from exc
        if not np.all(np.isfinite(values)):
            raise ValueError(f"流 {name} 的连续数值包含 NaN 或 Inf")

    mapped = _map_clock(
        timestamps,
        float(stream.get("clock_scale", 1.0)),
        int(stream.get("clock_offset_ns", 0)),
    )

    continuous_indices = tuple(stream.get("continuous_indices", ()))
    if signal_type == "joint_position":
        if values.ndim != 2:
            raise ValueError(f"关节位置流 {name} 的 values 必须是二维矩阵")
        if len(set(continuous_indices)) != len(continuous_indices) or any(
            index < 0 or index >= values.shape[1] for index in continuous_indices
        ):
            raise ValueError(f"流 {name} 的 continuous_indices 包含重复值或越界索引")
        values = values.copy()
        period = float(stream.get("position_period", 2 * np.pi))
        if not np.isfinite(period) or period <= 0:
            raise ValueError(f"流 {name} 的 position_period 必须是正有限数值")
        for index in continuous_indices:
            values[:, index] = np.unwrap(values[:, index], period=period)

    if signal_type == "quaternion":
        if values.shape != (len(timestamps), 4):
            raise ValueError(f"四元数流 {name} 必须是 N×4 的 xyzw 数组")
        norms = np.linalg.norm(values, axis=1)
        if np.any(norms <= np.finfo(np.float64).eps):
            raise ValueError(f"四元数流 {name} 包含零范数四元数")
        values = values / norms[:, None]
        # q 与 -q 表示同一旋转；统一相邻符号后可避免插值绕远路。
        for index in range(1, len(values)):
            if np.dot(values[index - 1], values[index]) < 0:
                values[index] *= -1

    return {
        "timestamps_ns": mapped,
        "values": values,
        "signal_type": signal_type,
        "estimated_rate_hz": _estimate_rate_hz(mapped),
        "max_source_delta_ns": stream.get("max_source_delta_ns"),
        "max_hold_ns": stream.get("max_hold_ns"),
    }


def _align_one(
    stream: Mapping[str, Any],
    timeline_ns: np.ndarray,
    default_max_source_delta_ns: int,
    default_max_hold_ns: int,
) -> dict[str, Any]:
    """按单个流的信号语义对齐到目标时间轴。

    返回值除对齐数据外，还保留每个目标点使用的原始索引、最近源时间差以及
    插值/保持标志。无论采用何种信号策略都禁止超出源流首尾时间范围外推。
    ``max_source_delta_ns`` 控制最近帧或插值跨度，``max_hold_ns`` 只控制因果保持。
    """
    timestamps = stream["timestamps_ns"]
    values = stream["values"]
    signal_type = stream["signal_type"]
    max_delta = stream["max_source_delta_ns"]
    max_hold = stream["max_hold_ns"]
    max_delta = default_max_source_delta_ns if max_delta is None else int(max_delta)
    max_hold = default_max_hold_ns if max_hold is None else int(max_hold)
    if max_delta < 0 or max_hold < 0:
        raise ValueError("max_source_delta_ns 和 max_hold_ns 必须是非负整数")

    aligned_values: list[Any | None] = []
    source_indices: list[list[int]] = []
    source_delta_ns: list[int | None] = []
    valid_mask: list[bool] = []
    interpolated_mask: list[bool] = []
    held_mask: list[bool] = []

    for target in timeline_ns.tolist():
        # 所有策略都禁止外推，目标点必须位于当前流的原始时间范围内。
        if target < int(timestamps[0]) or target > int(timestamps[-1]):
            aligned_values.append(None)
            source_indices.append([])
            source_delta_ns.append(None)
            valid_mask.append(False)
            interpolated_mask.append(False)
            held_mask.append(False)
            continue

        right = int(np.searchsorted(timestamps, target, side="left"))
        exact = right < len(timestamps) and int(timestamps[right]) == target
        if exact:
            aligned_values.append(np.asarray(values[right]).copy())
            source_indices.append([right])
            source_delta_ns.append(0)
            valid_mask.append(True)
            interpolated_mask.append(False)
            held_mask.append(False)
            continue

        left = right - 1
        if left < 0 or right >= len(timestamps):
            aligned_values.append(None)
            source_indices.append([])
            source_delta_ns.append(None)
            valid_mask.append(False)
            interpolated_mask.append(False)
            held_mask.append(False)
            continue
        left_delta = target - int(timestamps[left])
        right_delta = int(timestamps[right]) - target

        if signal_type in {"action", "discrete"}:
            # 命令和离散状态使用零阶保持，只从过去取值，避免未来动作泄漏。
            if left_delta <= max_hold:
                aligned_values.append(np.asarray(values[left]).copy())
                source_indices.append([left])
                source_delta_ns.append(left_delta)
                valid_mask.append(True)
                interpolated_mask.append(False)
                held_mask.append(True)
            else:
                aligned_values.append(None)
                source_indices.append([])
                source_delta_ns.append(None)
                valid_mask.append(False)
                interpolated_mask.append(False)
                held_mask.append(False)
            continue

        if signal_type in {"image", "pointcloud"}:
            # 图像和点云不生成合成观测，只选择时间最近的真实帧。
            selected = left if left_delta <= right_delta else right
            delta = min(left_delta, right_delta)
            if delta <= max_delta:
                aligned_values.append(np.asarray(values[selected]).copy())
                source_indices.append([selected])
                source_delta_ns.append(delta)
                valid_mask.append(True)
            else:
                aligned_values.append(None)
                source_indices.append([])
                source_delta_ns.append(None)
                valid_mask.append(False)
            interpolated_mask.append(False)
            held_mask.append(False)
            continue

        nearest_delta = min(left_delta, right_delta)
        if nearest_delta > max_delta:
            aligned_values.append(None)
            source_indices.append([])
            source_delta_ns.append(None)
            valid_mask.append(False)
            interpolated_mask.append(False)
            held_mask.append(False)
            continue

        fraction = left_delta / (left_delta + right_delta)
        if signal_type == "quaternion":
            aligned = _slerp(values[left], values[right], fraction)
        else:
            aligned = values[left] + (values[right] - values[left]) * fraction
        aligned_values.append(np.asarray(aligned).copy())
        source_indices.append([left, right])
        source_delta_ns.append(nearest_delta)
        valid_mask.append(True)
        interpolated_mask.append(True)
        held_mask.append(False)

    return {
        "signal_type": signal_type,
        "values": aligned_values,
        "source_indices": source_indices,
        "source_delta_ns": source_delta_ns,
        "valid_mask": valid_mask,
        "interpolated_mask": interpolated_mask,
        "held_mask": held_mask,
        "coverage_ratio": sum(valid_mask) / len(valid_mask) if valid_mask else 0.0,
    }


def align_time_series(
    streams: Mapping[str, Mapping[str, Any]],
    *,
    required_streams: Sequence[str] | None = None,
    target_hz: float | None = None,
    default_target_hz: float = 30.0,
    default_max_source_delta_ns: int = 50_000_000,
    default_max_hold_ns: int = 200_000_000,
) -> dict[str, Any]:
    """把多模态流对齐到最低可估计频率或显式目标频率的共同时间轴。

    Args:
        streams: 流名称到配置的映射。每个流必须含 ``timestamps_ns`` 与 ``values``，
            可配置 ``signal_type``、时钟线性映射和逐流时间容差。
        required_streams: 构造公共时间范围且必须有效的流；省略时所有流均为必需。
        target_hz: 显式目标频率。省略时选择可估计的必需流最低频率。
        default_target_hz: 所有必需流都只有一个样本、无法估频时的回退频率。
        default_max_source_delta_ns: 连续插值、图像和点云最近匹配的默认时间容差。
        default_max_hold_ns: action/discrete 因果零阶保持的默认最长陈旧时间。

    Returns:
        目标时间轴、频率来源、逐流来源索引/掩码和必需流联合有效掩码。必需流
        没有公共时间范围时返回 ``status=no_common_time_range``，不进行外推。

    Raises:
        ValueError: 流契约、时钟映射、频率或容差配置非法。

    Notes:
        线性时钟映射必须由外部同步或标定给出，本函数不从内容相关性猜测偏移。
        最低频率基线只减少无意义的上采样，不会丢弃各流原始数据和来源关系。
    """
    # 空映射无法定义必需流和公共时间范围，属于调用错误而非无公共区间。
    if not streams:
        raise ValueError("streams 不能为空")
    if not np.isfinite(default_target_hz) or default_target_hz <= 0:
        raise ValueError("default_target_hz 必须是正有限数值")
    if default_max_source_delta_ns < 0 or default_max_hold_ns < 0:
        raise ValueError("默认时间容差必须是非负整数纳秒")

    # 每个流先独立完成时间映射和语义预处理，再参与跨流公共范围计算。
    prepared = {name: _validate_stream(name, stream) for name, stream in streams.items()}
    required = list(required_streams) if required_streams is not None else list(prepared)
    if not required or len(set(required)) != len(required) or any(name not in prepared for name in required):
        raise ValueError("required_streams 必须是 streams 中不重复的非空名称列表")

    estimated_rates = {
        name: stream["estimated_rate_hz"]
        for name, stream in prepared.items()
        if stream["estimated_rate_hz"] is not None
    }
    # 默认基线只查看必需流，避免一个非关键低频诊断 topic 拖低整个训练时间轴。
    if target_hz is None:
        required_rates = [prepared[name]["estimated_rate_hz"] for name in required]
        available_rates = [rate for rate in required_rates if rate is not None]
        selected_hz = min(available_rates) if available_rates else default_target_hz
        frequency_source = "lowest_required_stream" if available_rates else "default"
    else:
        if not np.isfinite(target_hz) or target_hz <= 0:
            raise ValueError("target_hz 必须是正有限数值")
        selected_hz = float(target_hz)
        frequency_source = "explicit"

    # 公共区间取必需流交集，严格禁止在任何必需模态覆盖之外生成目标采样。
    start_ns = max(int(prepared[name]["timestamps_ns"][0]) for name in required)
    end_ns = min(int(prepared[name]["timestamps_ns"][-1]) for name in required)
    if start_ns > end_ns:
        return {
            "valid": False,
            "status": "no_common_time_range",
            "target_hz": selected_hz,
            "timeline_ns": np.array([], dtype=np.int64),
            "streams": {},
        }

    # 频率转换到最近整数纳秒步长；max(1, ...) 防止超高配置频率得到零步长。
    step_ns = max(1, int(round(1e9 / selected_hz)))
    timeline = np.arange(start_ns, end_ns + 1, step_ns, dtype=np.int64)
    aligned = {
        name: _align_one(stream, timeline, default_max_source_delta_ns, default_max_hold_ns)
        for name, stream in prepared.items()
    }
    # 联合掩码采用 AND，确保保留的训练时刻具备所有必需模态。
    required_valid = np.ones(len(timeline), dtype=bool)
    for name in required:
        required_valid &= np.asarray(aligned[name]["valid_mask"], dtype=bool)

    return {
        "valid": bool(len(timeline) and np.any(required_valid)),
        "status": "aligned" if len(timeline) and np.all(required_valid) else "partial",
        "target_hz": selected_hz,
        "frequency_source": frequency_source,
        "estimated_rates_hz": estimated_rates,
        "required_streams": required,
        "timeline_start_ns": start_ns,
        "timeline_end_ns": int(timeline[-1]) if len(timeline) else None,
        "timeline_ns": timeline,
        "required_valid_mask": required_valid,
        "streams": aligned,
    }


__all__ = ["align_time_series"]
