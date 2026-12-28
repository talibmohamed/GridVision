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
    image_parser = commands.add_parser("images", help="Development-only CNN experiments")
    image_commands = image_parser.add_subparsers(dest="image_stage", required=True)
    for stage in ("smoke", "train", "report"):
        image_command = image_commands.add_parser(stage)
        image_command.add_argument("--project-root", type=Path, default=Path.cwd())
        image_command.add_argument("--config", default="configs/images.yaml")
        if stage == "train":
            image_command.add_argument("--resume", action="store_true")
            image_command.add_argument(
                "--model", choices=("all", "resnet18", "efficientnet-b0"), default="all"
            )
            image_command.add_argument("--fold", type=int, choices=(0, 1, 2))
    dataset_parser = commands.add_parser(
        "dataset", help="Inspect, curate and validate real datasets"
    )
    dataset_commands = dataset_parser.add_subparsers(dest="dataset_command", required=True)
    dataset_stages = []
    for stage in ("inspect", "review", "finalize", "validate"):
        stage_parser = dataset_commands.add_parser(stage)
        stage_parser.add_argument("--project-root", type=Path, default=Path.cwd())
        stage_parser.add_argument("--config", default="configs/dataset.yaml")
        if stage == "validate":
            stage_parser.add_argument("--release", type=Path, required=True)
        dataset_stages.append(stage_parser)
    caption_parser = commands.add_parser("captions", help="Local caption benchmark and corpus")
    caption_commands = caption_parser.add_subparsers(dest="caption_stage", required=True)
    for stage in ("pilot", "prepare", "benchmark", "report", "freeze", "generate", "validate"):
        command = caption_commands.add_parser(stage)
        command.add_argument("--project-root", type=Path, default=Path.cwd())
        command.add_argument("--config", default="configs/captions.yaml")
        command.add_argument(
            "--model",
            default="blip-base",
            choices=("all", "blip-base", "florence-base", "florence-large", "qwen-3b"),
        )
        command.add_argument("--selection", type=Path)
        command.add_argument("--scope", choices=("development", "all"))
    for command in (validate, doctor, smoke_parser):
        command.add_argument("--project-root", type=Path, default=Path.cwd())
        command.add_argument("--config", default="configs/default.yaml")
    doctor.add_argument("--require-cuda", action="store_true")
    doctor.add_argument("--json-output", type=Path)
    args = parser.parse_args(argv)
    try:
        from gridvision.config import load_config

        config = load_config(args.project_root, args.config)
        if args.command == "images":
            from gridvision.images.commands import execute

            result = execute(config, args)
            return 0 if result["status"] in ("completed", "passed") else 2
        if args.command == "captions":
            from gridvision.captions.commands import execute
            from gridvision.runtime import run_context

            with run_context(config, list(argv) if argv is not None else sys.argv[1:]) as run:
                result = execute(config, args, run)
                run.metadata["caption_status"] = result.get("status", "completed")
            return 2 if result.get("status") == "partial" else 0
        if args.command == "dataset":
            from gridvision.data.pipeline import (
                finalize_dataset,
                inspect_dataset,
                validate_dataset,
            )
            from gridvision.runtime import run_context

            with run_context(config, list(argv) if argv is not None else sys.argv[1:]) as run:
                run.logger.info("Dataset stage: %s", args.dataset_command)
                if args.dataset_command in ("inspect", "review"):
                    result = inspect_dataset(config)
                elif args.dataset_command == "finalize":
                    result = finalize_dataset(config)
                else:
                    result = validate_dataset(config, args.release)
                    print(json.dumps(result, indent=2))
                run.metadata["dataset_status"] = result.get("status", "inspected")
                run.logger.info("Dataset stage completed: %s", result.get("status", "inspected"))
            return 2 if result.get("status") == "blocked" else 0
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
