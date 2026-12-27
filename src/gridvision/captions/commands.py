"""Thin caption CLI dispatch; each model benchmark uses a fresh process."""

import subprocess
import sys

from gridvision.captions.settings import paths
from gridvision.data.common import write_json


def execute(config, args, run):
    from gridvision.captions.assets import prepare
    from gridvision.captions.pilot import create_pilot
    from gridvision.captions.pipeline import benchmark, freeze, generate_corpus

    stage = args.caption_stage
    if stage == "pilot":
        return create_pilot(config)
    if stage == "prepare":
        return prepare(config, args.model)
    if stage == "benchmark":
        if args.model != "all":
            return benchmark(config, args.model, run)
        outcomes = {}
        for name in ("blip-base", "florence-base", "florence-large"):
            directory = paths(config)["work_dir"] / name
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / "execution.log").open("w", encoding="utf-8") as log:
                process = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "gridvision",
                        "captions",
                        "benchmark",
                        "--model",
                        name,
                        "--project-root",
                        str(config.project_root),
                        "--config",
                        str(args.config),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    cwd=config.project_root,
                )
            outcomes[name] = {"exit_code": process.returncode}
            write_json(paths(config)["work_dir"] / "execution-status.json", outcomes)
            print(f"{name} exited {process.returncode}; evidence: {directory}", flush=True)
        return {
            "status": "benchmarked"
            if all(v["exit_code"] == 0 for v in outcomes.values())
            else "partial",
            **outcomes,
        }
    if stage == "freeze":
        if args.selection is None:
            raise ValueError("An actual accepted selection file is required")
        return freeze(config, config.project_root / args.selection)
    if stage == "generate":
        return generate_corpus(config, args.scope)
    if stage == "report":
        from gridvision.captions.reporting import build_report

        return build_report(config)
    if stage == "validate":
        from gridvision.captions.pipeline import validate_pilot, validate_saved_corpus

        if args.scope:
            return validate_saved_corpus(config, args.scope)

        return validate_pilot(config, args.model)
    raise ValueError(f"Unknown caption stage: {stage}")
