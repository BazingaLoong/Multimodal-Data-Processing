"""数据处理 Agent 可见的领域算法目录。"""

from __future__ import annotations

from typing import Any


OPERATORS: tuple[dict[str, Any], ...] = (
    {"name": "timestamp_rollback", "stage": "validate_mcap", "runner": "mcap-validator", "status": "integrated"},
    {"name": "effective_duration", "stage": "validate_mcap", "runner": "mcap-validator", "status": "integrated"},
    {"name": "crc_validation", "stage": "validate_mcap", "runner": "mcap-validator", "status": "integrated"},
    {"name": "frame_loss", "stage": "validate_mcap", "runner": "mcap-validator", "status": "integrated"},
    {"name": "topic_integrity", "stage": "validate_mcap", "runner": "mcap-validator", "status": "integrated"},
    {"name": "invalid_image_filter", "stage": "quality", "runner": "embodied-pipeline", "status": "integrated"},
    {"name": "action_discontinuity", "stage": "postprocess", "runner": "embodied-pipeline", "status": "integrated"},
    {"name": "invalid_segment_crop", "stage": "postprocess", "runner": "embodied-pipeline", "status": "integrated"},
    {"name": "action_smoothing", "stage": "postprocess", "runner": "embodied-pipeline", "status": "integrated"},
    {"name": "collision_severity", "stage": "quality", "runner": "python-api", "status": "available"},
    {"name": "joint_limit", "stage": "quality", "runner": "python-api", "status": "available"},
    {"name": "singularity", "stage": "quality", "runner": "python-api", "status": "available"},
    {"name": "multiview_alignment", "stage": "quality", "runner": "python-api", "status": "available"},
    {"name": "idle_interval", "stage": "quality", "runner": "python-api", "status": "available"},
    {"name": "timestamp_alignment", "stage": "align", "runner": "python-api", "status": "available"},
    {"name": "action_space_transform", "stage": "postprocess", "runner": "python-api", "status": "available"},
)


def operator_catalog() -> dict[str, Any]:
    integrated = sum(item["status"] == "integrated" for item in OPERATORS)
    return {
        "operator_count": len(OPERATORS),
        "integrated_count": integrated,
        "available_count": len(OPERATORS) - integrated,
        "operators": [dict(item) for item in OPERATORS],
        "notes": {
            "integrated": "已由 Agent/CLI 编排并持久化报告",
            "available": "算法 API 已完成，需上游提供专用证据或机器人模型后才能编排",
        },
    }


__all__ = ["OPERATORS", "operator_catalog"]
