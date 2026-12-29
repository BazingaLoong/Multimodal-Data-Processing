#!/usr/bin/env python3
"""Minimal stdin/stdout protocol example for a local annotation model."""

import json
import sys


def main() -> None:
    context = json.load(sys.stdin)
    modality = context["modality"]
    metadata = context.get("metadata", {})
    result = {
        "model": "local_command_example",
        "labels": [modality, "auto_annotated"],
        "summary": f"Local annotation placeholder for {context['asset_id']}",
        "attributes": {"width": metadata.get("width"), "height": metadata.get("height")},
    }
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
