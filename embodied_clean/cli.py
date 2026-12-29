from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .errors import ConfigError, VerificationError
from .orchestrator import inspect_input, run_cleaning, verify_run


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="embodied-clean", description="P3 多模态数据清洗")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "resume"):
        command = commands.add_parser(name)
        command.add_argument("--config")
        command.add_argument("--input")
        command.add_argument("--manifest")
        command.add_argument("--output")
        command.add_argument("--approve-critical", action="store_true")
    inspect = commands.add_parser("inspect")
    inspect.add_argument("--config")
    inspect.add_argument("--input")
    inspect.add_argument("--manifest")
    validate = commands.add_parser("validate-config")
    validate.add_argument("--config", required=True)
    verify = commands.add_parser("verify-run")
    verify.add_argument("--run", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "verify-run":
            print(json.dumps(verify_run(args.run), ensure_ascii=False, indent=2))
            return 0
        if args.command == "validate-config":
            config = load_config(args.config)
            print(json.dumps({"status": "valid", "input_root": config["input_root"], "output_root": config["output_root"]}, ensure_ascii=False, indent=2))
            return 0
        if args.command == "inspect":
            config = load_config(args.config, {"input_root": args.input}, require_paths=False)
            if not config.get("input_root"):
                raise ConfigError("inspect 需要 --input 或配置 input_root")
            print(json.dumps(inspect_input(config, args.manifest), ensure_ascii=False, indent=2))
            return 0
        config = load_config(args.config, {"input_root": args.input, "output_root": args.output})
        report = run_cleaning(
            config,
            args.manifest,
            approve_critical=args.approve_critical,
            resume=args.command == "resume",
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 2 if report["status"] == "needs_confirmation" else 0
    except VerificationError as exc:
        print(json.dumps({"status": "verification_failed", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 3
    except (ConfigError, OSError, ValueError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
