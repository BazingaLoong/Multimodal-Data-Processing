from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import apply_overrides, load_config, validate_config
from .pipeline import Pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="embodied-pipeline",
        description="本地具身智能多模态数据处理 Agent",
    )
    parser.add_argument("--input", required=True, help="原始数据目录；可包含 manifest.jsonl，或按目录组织 episode")
    parser.add_argument("--output", help="本次运行输出目录；默认 runs/<run_id>")
    parser.add_argument("--config", help="JSON 配置文件；与内置默认配置深度合并")
    parser.add_argument("--prompt", default="执行完整流程", help="自然语言任务提示词")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE", help="覆盖配置，如 parameters.image.min_sharpness=12")
    parser.add_argument("--approve-critical", action="store_true", help="授权跨过质检失败率、缺失算子等关键确认点")
    parser.add_argument("--dry-run", action="store_true", help="只输出意图、阶段与算子计划，不执行")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = apply_overrides(load_config(args.config), args.overrides)
        validate_config(config)
        output = args.output or f"runs/pending-plan"
        pipeline = Pipeline(args.input, output, config, args.prompt, args.approve_critical)
        if args.output is None:
            pipeline.output_dir = (Path("runs") / pipeline.run_id).resolve()
        if args.dry_run:
            print(json.dumps(pipeline.plan(), ensure_ascii=False, indent=2))
            return 0
        report = pipeline.run()
        print(json.dumps({"status": report["status"], "run_id": report["run_id"], **report["summary"], "report": str(pipeline.output_dir / "reports" / "pipeline_report.json")}, ensure_ascii=False, indent=2))
        return 2 if report["status"] == "needs_confirmation" else 0 if report["status"] == "success" else 1
    except Exception as exc:
        print(json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
