"""Command-line entry points for the GridVision foundation."""

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GridVision reproducible experiment foundation")
    commands = parser.add_subparsers(dest="command", required=True)
    config_parser = commands.add_parser("config", help="Validate YAML settings")
    config_commands = config_parser.add_subparsers(dest="config_command", required=True)
    validate = config_commands.add_parser("validate")
    doctor = commands.add_parser(
        "doctor", help="Inspect the environment and optionally verify CUDA"
    )
    smoke_parser = commands.add_parser("smoke", help="Run a synthetic foundation check")
    for command in (validate, doctor, smoke_parser):
        command.add_argument("--project-root", type=Path, default=Path.cwd())
        command.add_argument("--config", default="configs/default.yaml")
    doctor.add_argument("--require-cuda", action="store_true")
    doctor.add_argument("--json-output", type=Path)
    args = parser.parse_args(argv)
    try:
        from gridvision.config import load_config

        config = load_config(args.project_root, args.config)
        if args.command == "config":
            print(json.dumps(config.as_dict(), indent=2))
            return 0
        if args.command == "doctor":
            from gridvision.hardware import environment_report

            destination = config.output_path(args.json_output) if args.json_output else None
            report = environment_report(config.project_root, args.require_cuda)
            print(
                f"Python {report['python']} | PyTorch {report['torch']} | "
                f"Torchvision {report['torchvision']} | CUDA build {report['cuda_build']}"
            )
            print(
                f"GPU: {report['gpu_name']} | memory: {report['gpu_memory_bytes']} bytes | "
                f"driver: {report['driver_version']}"
            )
            print(f"CUDA execution: {report['cuda_execution']} | result: {report['cuda_result']}")
            if destination:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                print(f"JSON report: {destination}")
            if report["error"]:
                print(report["error"], file=sys.stderr)
            return 1 if args.require_cuda and report["cuda_execution"] != "passed" else 0
        from gridvision.runtime import smoke

        print(smoke(config, list(argv) if argv is not None else sys.argv[1:]))
        return 0
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f"GridVision: {exc}", file=sys.stderr)
        return 1
