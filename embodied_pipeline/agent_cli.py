"""统一数据处理 Agent 命令入口，复用现有三个稳定执行器。"""

from __future__ import annotations

import json
import sys

from embodied_clean.cli import main as clean_main

from .cli import main as pipeline_main
from .mcap_validation import main as mcap_main
from .operator_catalog import operator_catalog


HELP = """usage: embodied-agent <command> [args]

commands:
  clean <run|resume|inspect|validate-config|verify-run>  P3 严格数据清洗
  process <pipeline args>                               多模态主流水线（含后处理）
  validate-mcap <mcap-validator args>                   ROS2 MCAP 完整性与时序检测
  catalog                                               输出算子目录与集成状态
"""


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] in {"-h", "--help", "help"}:
        print(HELP)
        return 0
    command, child_arguments = arguments[0], arguments[1:]
    if command == "catalog":
        print(json.dumps(operator_catalog(), ensure_ascii=False, indent=2))
        return 0
    if command == "clean":
        return clean_main(child_arguments)
    if command == "process":
        return pipeline_main(child_arguments)
    if command == "validate-mcap":
        return mcap_main(child_arguments)
    print(json.dumps({"status": "error", "error": f"未知 Agent 命令: {command}"}, ensure_ascii=False), file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
