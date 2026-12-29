from __future__ import annotations

import re
from typing import Any


STAGE_TERMS = {
    "clean": ("清洗", "clean"),
    "quality": ("质检", "质量检查", "质量评估", "quality", "qc", "validate"),
    "postprocess": ("后处理", "预处理", "动作平滑", "无效片段裁剪", "postprocess", "preprocess", "smooth", "crop"),
    "annotate": ("标注", "打标", "annotate", "label"),
    "align": ("对齐", "时间同步", "时序同步", "align", "alignment", "synchronize"),
    "export": ("导出", "标准化", "发布", "export", "normalize", "publish"),
}
MODALITY_TERMS = {
    "image": ("图像", "图片", "image", "rgb", "视觉"),
    "video": ("视频", "video"),
    "audio": ("语音", "音频", "麦克风", "audio", "speech", "microphone"),
    "pointcloud": ("点云", "point cloud", "pointcloud", "lidar", "深度图"),
    "text": ("文本", "语言", "指令", "text", "language", "instruction"),
    "sensor": ("传感器", "时序", "imu", "力矩", "触觉", "sensor", "timeseries"),
    "trajectory": ("轨迹", "关节", "动作序列", "trajectory", "trajectories", "joint"),
}
CANONICAL_STAGES = ("clean", "quality", "postprocess", "annotate", "align", "export")


def parse_intent(prompt: str, config: dict[str, Any]) -> dict[str, Any]:
    normalized = prompt.lower()
    matched_terms: dict[str, list[str]] = {"stages": [], "modalities": []}
    requested_stages = []
    requested_modalities = []

    full_flow = any(term in normalized for term in ("全流程", "完整流程", "流水线", "full pipeline", "end-to-end"))
    for stage, terms in STAGE_TERMS.items():
        for term in terms:
            if term in normalized and not re.search(rf"(不|跳过|无需|no|skip)[^，。,.；;]{{0,4}}{re.escape(term)}", normalized):
                requested_stages.append(stage)
                matched_terms["stages"].append(term)
                break
    for modality, terms in MODALITY_TERMS.items():
        for term in terms:
            if term in normalized:
                requested_modalities.append(modality)
                matched_terms["modalities"].append(term)
                break

    if full_flow or not requested_stages:
        requested_stages = list(CANONICAL_STAGES)
    if not requested_modalities:
        requested_modalities = list(MODALITY_TERMS)

    configured_stages = config.get("pipeline", {}).get("stages") or []
    if configured_stages:
        requested_stages = [stage for stage in CANONICAL_STAGES if stage in configured_stages]

    requested_stages = [stage for stage in CANONICAL_STAGES if stage in requested_stages]
    effective = set(requested_stages)
    if effective & {"quality", "postprocess", "annotate", "export"}:
        effective.add("clean")
    if "postprocess" in effective:
        effective.add("quality")
    if "align" in effective:
        effective.update({"clean", "quality"})
    effective_stages = [stage for stage in CANONICAL_STAGES if stage in effective]
    return {
        "prompt": prompt,
        "requested_stages": requested_stages,
        "effective_stages": effective_stages,
        "modalities": [modality for modality in MODALITY_TERMS if modality in requested_modalities],
        "matched_terms": matched_terms,
        "fallback_to_full_pipeline": not matched_terms["stages"],
        "config_stage_override": bool(configured_stages),
    }
