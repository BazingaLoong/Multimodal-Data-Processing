"""已解码图像的内容可用性检测与过滤索引生成算法。

本模块只分析像素内容，不负责文件解码、删除或覆盖源图像。调用方根据返回的
``valid_indices`` 和 ``invalid_indices`` 决定后续数据路由，从而保留完整审计链。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _to_gray_255(image: np.ndarray) -> tuple[np.ndarray | None, float, str | None]:
    """将常见灰度/RGB/RGBA 图像转成 0~255 灰度，并报告有限像素比例。

    返回 ``(gray, finite_ratio, error)``。数据形状或类型不可解释时不抛出异常，
    而是作为无效内容写入报告，便于批量任务继续处理其他图像。
    """
    array = np.asarray(image)
    if array.ndim == 2:
        channels = array[..., None]
    elif array.ndim == 3 and array.shape[2] in {1, 3, 4}:
        channels = array
    else:
        return None, 0.0, "unsupported_shape"
    if channels.shape[0] == 0 or channels.shape[1] == 0:
        return None, 0.0, "empty_image"
    if array.dtype.kind not in {"u", "i", "f"}:
        return None, 0.0, "unsupported_dtype"

    values = channels.astype(np.float64, copy=False)
    finite_mask = np.isfinite(values)
    finite_ratio = float(np.mean(finite_mask))
    finite_values = values[finite_mask]
    if finite_values.size == 0:
        return None, finite_ratio, "no_finite_pixels"

    # 非有限像素先用有限像素中位数填充，只为计算稳定指标；是否可用仍由
    # finite_ratio 阈值单独决定，填充不会掩盖坏像素比例。
    fill_value = float(np.median(finite_values))
    values = np.where(finite_mask, values, fill_value)

    if array.dtype.kind in {"u", "i"}:
        dtype_info = np.iinfo(array.dtype)
        if dtype_info.max <= 0:
            return None, finite_ratio, "unsupported_dtype_range"
        # uint8、uint16 等整数图像统一映射到 8 bit 指标空间。
        values = np.clip(values, 0, dtype_info.max) * (255.0 / dtype_info.max)
    else:
        # 浮点图像常见范围为 [0,1] 或 [0,255]；其他值按 [0,255] 截断，
        # 同时把原始范围写入指标，避免静默改变内容解释。
        if float(np.min(finite_values)) >= 0 and float(np.max(finite_values)) <= 1.0:
            values = values * 255.0
        else:
            values = np.clip(values, 0.0, 255.0)

    if values.shape[2] == 1:
        gray = values[..., 0]
    else:
        # RGBA 的 alpha 通道不参与内容亮度；透明图像的背景策略应由上游统一。
        rgb = values[..., :3]
        gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return gray, finite_ratio, None


def analyze_image_usability(
    image: np.ndarray,
    *,
    min_width: int = 32,
    min_height: int = 32,
    min_finite_ratio: float = 0.999,
    dark_threshold: float = 10.0,
    bright_threshold: float = 245.0,
    max_dark_ratio: float = 0.98,
    max_bright_ratio: float = 0.98,
    min_contrast_std: float = 5.0,
    min_entropy_bits: float = 1.0,
    min_gradient_sharpness: float = 4.0,
) -> dict[str, Any]:
    """分析单张已解码图像，返回内容指标、检查项和过滤原因。

    Args:
        image: 已解码二维灰度或三维 Gray/RGB/RGBA 数组。
        min_width/min_height: 最小有效空间分辨率。
        min_finite_ratio: 浮点或转换后像素中有限值的最低比例。
        dark_threshold/bright_threshold: 0–255 灰度空间中的暗、亮像素边界。
        max_dark_ratio/max_bright_ratio: 暗像素或亮像素允许的最大占比。
        min_contrast_std: 灰度标准差下限。
        min_entropy_bits: 256 桶灰度直方图 Shannon 熵下限。
        min_gradient_sharpness: 水平和垂直相邻梯度平方均值之和的下限。

    Returns:
        含 ``valid``、严重度、原始形状/类型、全部指标、逐项布尔检查和失败原因
        的字典。可解释但未通过内容阈值的图像为 serious；形状/类型不可解释为
        critical。

    Raises:
        ValueError: 配置阈值本身非法。单张图像内容非法不会抛出，而会生成报告。

    Notes:
        指标在统一 8 bit 灰度空间计算，适用于常规可见光图像。深度图、热成像
        或语义 mask 应使用独立阈值，不能直接沿用默认配置。
    """
    # 配置错误会影响整批数据，必须在分析像素前失败；单图坏数据则进入结果报告。
    if min_width < 1 or min_height < 1:
        raise ValueError("最小图像宽高必须 >= 1")
    for name, value in (
        ("min_finite_ratio", min_finite_ratio),
        ("max_dark_ratio", max_dark_ratio),
        ("max_bright_ratio", max_bright_ratio),
    ):
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} 必须是 [0, 1] 内的有限数值")
    if not 0 <= dark_threshold < bright_threshold <= 255:
        raise ValueError("亮度阈值必须满足 0 <= dark < bright <= 255")
    if any(
        not np.isfinite(value) or value < 0
        for value in (min_contrast_std, min_entropy_bits, min_gradient_sharpness)
    ):
        raise ValueError("对比度、熵和清晰度阈值必须是非负有限数值")

    # 保留原始 shape/dtype 供审计，灰度转换只创建指标视图，不修改输入图像。
    array = np.asarray(image)
    gray, finite_ratio, error = _to_gray_255(array)
    if gray is None:
        return {
            "valid": False,
            "severity_level": 3,
            "severity": "critical",
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "metrics": {"finite_ratio": finite_ratio},
            "checks": {"decodable_pixels": False},
            "reasons": [error or "invalid_image"],
        }

    height, width = gray.shape
    dark_ratio = float(np.mean(gray <= dark_threshold))
    bright_ratio = float(np.mean(gray >= bright_threshold))
    contrast_std = float(np.std(gray))

    # 固定 256 桶直方图使不同整数位深和浮点输入得到可比较的信息熵。
    histogram, _ = np.histogram(gray, bins=256, range=(0.0, 256.0))
    probabilities = histogram[histogram > 0].astype(np.float64) / gray.size
    entropy_bits = float(-np.sum(probabilities * np.log2(probabilities)))

    # 使用相邻像素梯度平方均值作为无依赖清晰度指标。它不等价于语义质量，
    # 但可稳定识别纯色、镜头盖遮挡和严重失焦造成的低频图像。
    horizontal = np.diff(gray, axis=1)
    vertical = np.diff(gray, axis=0)
    horizontal_energy = float(np.mean(horizontal * horizontal)) if horizontal.size else 0.0
    vertical_energy = float(np.mean(vertical * vertical)) if vertical.size else 0.0
    gradient_sharpness = horizontal_energy + vertical_energy

    # 所有规则采用硬 AND；返回逐项结果使调用方可以统计主要过滤原因并重新标定。
    checks = {
        "min_width": width >= min_width,
        "min_height": height >= min_height,
        "min_finite_ratio": finite_ratio >= min_finite_ratio,
        "max_dark_ratio": dark_ratio <= max_dark_ratio,
        "max_bright_ratio": bright_ratio <= max_bright_ratio,
        "min_contrast_std": contrast_std >= min_contrast_std,
        "min_entropy_bits": entropy_bits >= min_entropy_bits,
        "min_gradient_sharpness": gradient_sharpness >= min_gradient_sharpness,
    }
    reasons = [name for name, passed in checks.items() if not passed]
    return {
        "valid": not reasons,
        "severity_level": 0 if not reasons else 2,
        "severity": "normal" if not reasons else "serious",
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "metrics": {
            "width": width,
            "height": height,
            "finite_ratio": round(finite_ratio, 9),
            "dark_ratio": round(dark_ratio, 9),
            "bright_ratio": round(bright_ratio, 9),
            "contrast_std": round(contrast_std, 6),
            "entropy_bits": round(entropy_bits, 6),
            "gradient_sharpness": round(gradient_sharpness, 6),
        },
        "checks": checks,
        "reasons": reasons,
    }


def filter_invalid_images(
    images: Sequence[np.ndarray],
    **thresholds: Any,
) -> dict[str, Any]:
    """批量分析图像并返回稳定的保留/过滤索引，不修改输入序列。

    Args:
        images: 已解码图像序列，返回索引严格对应其输入顺序。
        **thresholds: 原样转发给 :func:`analyze_image_usability` 的阈值覆盖。

    Returns:
        批次结论、有效/无效数量和索引，以及每张图像的完整分析报告。函数不删除、
        覆盖或重排源图像，实际数据路由由调用方依据索引执行。
    """
    # 列表推导保持一图一报告；阈值错误立即终止，内容错误则留在对应图像报告中。
    reports = [analyze_image_usability(image, **thresholds) for image in images]
    valid_indices = [index for index, report in enumerate(reports) if report["valid"]]
    invalid_indices = [index for index, report in enumerate(reports) if not report["valid"]]
    return {
        "valid": not invalid_indices,
        "image_count": len(reports),
        "valid_count": len(valid_indices),
        "invalid_count": len(invalid_indices),
        "valid_indices": valid_indices,
        "invalid_indices": invalid_indices,
        "images": reports,
    }


__all__ = ["analyze_image_usability", "filter_invalid_images"]
