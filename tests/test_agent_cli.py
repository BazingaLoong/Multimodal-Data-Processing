from __future__ import annotations

import json

from embodied_pipeline.agent_cli import main
from embodied_pipeline.operator_catalog import operator_catalog


def test_catalog_exposes_all_developed_algorithms(capsys) -> None:
    assert main(["catalog"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["operator_count"] == 16
    assert payload["integrated_count"] == 9
    assert {item["name"] for item in payload["operators"]} == {
        "timestamp_rollback",
        "effective_duration",
        "crc_validation",
        "frame_loss",
        "topic_integrity",
        "invalid_image_filter",
        "action_discontinuity",
        "invalid_segment_crop",
        "action_smoothing",
        "collision_severity",
        "joint_limit",
        "singularity",
        "multiview_alignment",
        "idle_interval",
        "timestamp_alignment",
        "action_space_transform",
    }


def test_catalog_returns_fresh_rows() -> None:
    first = operator_catalog()
    first["operators"][0]["status"] = "changed"
    assert operator_catalog()["operators"][0]["status"] == "integrated"


def test_unknown_agent_command_has_stable_error(capsys) -> None:
    assert main(["unknown"]) == 1
    payload = json.loads(capsys.readouterr().err)
    assert payload["status"] == "error"
