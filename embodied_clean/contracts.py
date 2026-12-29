from __future__ import annotations

from typing import Any


SEVERITY_ORDER = {"fatal": 0, "reviewable": 1, "duplicate": 2, "repairable": 3, "warning": 4}
OPERATOR_VERSIONS = {
    "image": "p3-image-v1.0.0",
    "audio": "p3-audio-v1.0.0",
    "text": "p3-text-v1.0.0",
    "sensor_series": "p3-sensor-v1.0.0",
}
MODALITIES = tuple(OPERATOR_VERSIONS)


def issue(
    code: str,
    severity: str,
    message: str,
    *,
    location: str = "",
    action: str = "none",
    rule_version: str = "p3-clean-v1",
) -> dict[str, Any]:
    return {
        "code": code,
        "severity": severity,
        "message": message,
        "location": location,
        "action": action,
        "rule_version": rule_version,
    }


def sort_issues(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(items, key=lambda item: (SEVERITY_ORDER[item["severity"]], item["code"], item.get("location", "")))
