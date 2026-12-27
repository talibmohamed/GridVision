"""Locked Qwen confirmation and explicitly accepted corpus; no model downloads."""

import ctypes
import inspect
import json
import platform
import re
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from gridvision.captions.cleaning import Cleaner
from gridvision.captions.diagnostic import qwen_clean
from gridvision.captions.gguf import Monitor, Server, image_request, request
from gridvision.captions.gguf_assets import gpu_snapshot
from gridvision.captions.gguf_assets import settings as gguf_settings
from gridvision.captions.pilot import load_pixels, source_data
from gridvision.captions.pipeline import atomic_json
from gridvision.config import load_config
from gridvision.data.common import checksum, identity, read_rows, write_json, write_rows

OUTPUT = "results/caption-corpus/qwen3-2e499524895fae75035d0722"
DIAGNOSTIC = "results/caption-diagnostic/development-1000"
GGUF = "results/caption-gguf/62e1d06b50f79bb4a4dc311b"


class DurableMonitor(Monitor):
    """Persist each GPU observation so a stopped process cannot lose its telemetry."""

    def __init__(self, directory):
        self.path = directory / "gpu-samples.jsonl"
        super().__init__()

    def sample(self):
        while not self.stop.is_set():
            try:
                value = {"time": time.perf_counter(), "utc": now(), **gpu_snapshot()}
                self.samples.append(value)
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(value) + "\n")
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                self.errors.append(str(exc))
            self.stop.wait(0.5)


def now():
    return datetime.now(UTC).isoformat()


def immutable_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Immutable record differs: {path}")
    else:
        atomic_json(path, value)


def code_identity():
    return {
        name: identity(inspect.getsource(obj))
        for name, obj in (
            ("cleaner", Cleaner),
            ("minimal_filter", qwen_clean),
            ("request", image_request),
            ("backend", Server),
            ("pixels", load_pixels),
        )
    }


def lock_candidate(root):
    target = root / OUTPUT
    target.mkdir(parents=True, exist_ok=True)
    if (target / "candidate.json").exists():
        return checked_candidate(root)
    cfg = gguf_settings(root)
    diagnostic = json.loads((root / DIAGNOSTIC / "qwen3/profile.json").read_text())
    generation = diagnostic["generation_profile"]
    for key in ("prompt", "image_longest_edge"):
        if cfg[key] != generation[key]:
            raise ValueError("Candidate differs from the successful feasibility configuration")
    if [cfg["image_min_tokens"], cfg["image_max_tokens"]] != generation["image_token_bounds"]:
        raise ValueError("Image budget differs")
    if (
        cfg["models"]["qwen3"] != generation["model_assets"]
        or cfg["runtime"] != generation["runtime"]
    ):
        raise ValueError("Candidate assets differ")
    if checksum(root / "uv.lock") != generation["lock_sha256"]:
        raise ValueError("Locked Python environment differs")
    rules = root / "configs/caption-identifiers.yaml"
    if checksum(rules) != generation["audit_rules_sha256"]:
        raise ValueError("Identifier policy differs")
    shutil.copyfile(rules, target / "identifier-rules.yaml")
    preserved = json.loads((root / DIAGNOSTIC / "protocol.json").read_text())["preserved_checksums"]
    index = json.loads((root / DIAGNOSTIC / "evidence-index.json").read_text())
    for row in index["files"]:
        preserved[f"{DIAGNOSTIC}/{row['path']}"] = row["sha256"]
    preserved[f"{DIAGNOSTIC}/evidence-index.json"] = checksum(
        root / DIAGNOSTIC / "evidence-index.json"
    )
    for path, digest in preserved.items():
        if checksum(root / path) != digest:
            raise ValueError(f"Previous evidence differs: {path}")
    config = load_config(root, "configs/captions-more-detailed-160.yaml")
    release, samples = source_data(config)
    reserved = read_rows(root / GGUF / "confirmation-reserved.jsonl")
    lookup = {r["sample_id"]: r for r in samples}
    for row in reserved:
        if row["partition"] != "development":
            raise ValueError("Confirmation must be development-only")
        if any(row[k] != v for k, v in lookup[row["sample_id"]].items()):
            raise ValueError("Reserved confirmation join differs")
    prior = read_rows(root / DIAGNOSTIC / "samples.jsonl")
    if {r["group_id"] for r in prior} & {r["group_id"] for r in reserved}:
        raise ValueError("Confirmation overlaps diagnostic")
    native = json.loads((root / DIAGNOSTIC / "qwen3/server-properties.json").read_text())
    candidate = {
        "source_release": release["id"],
        "generation_profile": generation,
        "filter_version": "minimal-global-delete-v1",
        "rules_sha256": checksum(rules),
        "rules_digest": diagnostic["rules_digest"],
        "code": code_identity(),
        "native_chat_template": native["chat_template"],
        "confirmation_manifest_sha256": checksum(root / GGUF / "confirmation-reserved.jsonl"),
        "source_manifest_sha256": checksum(
            root / "data/manifests" / release["id"] / "samples.jsonl"
        ),
        "preserved_checksums": preserved,
        "authorization": (
            "User approved utility-based Qwen3 selection; final reserved confirmation, "
            "then conditionally all 18099 captions; no neural training/archive"
        ),
        "selection_basis": "downstream utility; historical quality gates remain failed",
        "stop_checks": [
            "generation failure",
            "mapping/integrity failure",
            "empty/degenerate text",
            "residual known aliases/digits/placeholders",
            "manual confirmation identifier leakage",
        ],
        "production_accepted": False,
        "python_version": platform.python_version(),
    }
    candidate["id"] = identity(candidate)
    immutable_json(target / "candidate.json", candidate)
    write_rows(target / "confirmation-samples.jsonl", [lookup[r["sample_id"]] for r in reserved])
    write_json(target / "candidate-created.json", {"utc": now(), "id": candidate["id"]})
    return candidate


def checked_candidate(root):
    target = root / OUTPUT
    candidate = json.loads((target / "candidate.json").read_text())
    if candidate["id"] != identity({k: v for k, v in candidate.items() if k != "id"}):
        raise ValueError("Candidate identity mismatch")
    if code_identity() != candidate["code"]:
        raise ValueError("Frozen semantic code changed")
    if candidate["python_version"] != platform.python_version():
        raise ValueError("Frozen Python version changed")
    if checksum(target / "identifier-rules.yaml") != candidate["rules_sha256"]:
        raise ValueError("Frozen rules changed")
    if checksum(root / "uv.lock") != candidate["generation_profile"]["lock_sha256"]:
        raise ValueError("Python lock changed")
    cfg = gguf_settings(root)
    gen = candidate["generation_profile"]
    if checksum(root / "src/gridvision/captions/gguf.py") != gen["adapter_sha256"]:
        raise ValueError("Pinned backend adapter source changed")
    if any(cfg[k] != gen[k] for k in ("prompt", "image_longest_edge")):
        raise ValueError("Frozen prompt/image policy changed")
    if cfg["models"]["qwen3"] != gen["model_assets"] or cfg["runtime"] != gen["runtime"]:
        raise ValueError("Frozen assets changed")
    if [cfg["image_min_tokens"], cfg["image_max_tokens"]] != gen["image_token_bounds"]:
        raise ValueError("Frozen image tokens changed")
    if (
        checksum(root / GGUF / "confirmation-reserved.jsonl")
        != candidate["confirmation_manifest_sha256"]
    ):
        raise ValueError("Reserved manifest changed")
    manifest = root / "data/manifests" / candidate["source_release"] / "samples.jsonl"
    if checksum(manifest) != candidate["source_manifest_sha256"]:
        raise ValueError("Frozen dataset partitions changed")
    return candidate


def scope_rows(source, reserved, scope):
    lookup = {r["sample_id"]: r for r in source}
    if scope == "confirmation":
        if len(reserved) != 20 or len({r["group_id"] for r in reserved}) != 20:
            raise ValueError("Invalid reserved confirmation size/groups")
        for row in reserved:
            if row["partition"] != "development":
                raise ValueError("Held-out row rejected before confirmation decode")
            if row != lookup[row["sample_id"]]:
                raise ValueError("Reserved confirmation join mismatch")
        return reserved
    if scope != "corpus":
        raise ValueError("Unsupported production scope")
    return sorted(source, key=lambda r: (r["partition"] != "development", r["sample_id"]))


def audit(text, cleaner):
    flags = []
    if cleaner.pattern.search(text) or any(p.search(text) for p in cleaner.chassis_patterns):
        flags.append("explicit_identifier")
    if re.search(r"\d", text):
        flags.append("numeric_content")
    if "[identifier]" in text:
        flags.append("placeholder")
    if not text or re.fullmatch(r"(.)\1{20,}", text):
        flags.append("empty_or_degenerate")
    return flags


def validate_cache(saved, row, candidate):
    if saved.get("profile_id") != candidate["generation_profile"]["id"]:
        raise ValueError("Cached generation identity differs")
    if saved.get("crop_sha256") != row["crop_sha256"]:
        raise ValueError("Cached crop checksum differs")
    if saved.get("status") != "success":
        return False
    response = saved["response"]
    if response["system_fingerprint"] != "b13171-88405c1af":
        raise ValueError("Cached runtime differs")
    if response["choices"][0]["message"]["content"] != saved["raw_caption"]:
        raise ValueError("Cached response differs from raw caption")
    return True


def cached_inputs(root, candidate):
    result = {}
    for folder in (f"{DIAGNOSTIC}/qwen3", f"{GGUF}/qwen3/screen"):
        for row in read_rows(root / folder / "captions.jsonl"):
            if validate_cache(row, row, candidate):
                result.setdefault(row["crop_sha256"], {**row, "cache_origin": folder})
    return result


def acceptance(root, candidate):
    target = root / OUTPUT
    record = json.loads((target / "acceptance.json").read_text())
    report = target / "confirmation/assessment.json"
    if record["candidate_id"] != candidate["id"] or record["confirmation_sha256"] != checksum(
        report
    ):
        raise ValueError("Production acceptance identity mismatch")
    if (
        not record["production_accepted"]
        or not json.loads(report.read_text())["operational_passed"]
    ):
        raise ValueError("Production not accepted")
    return record


def run(root, scope, max_new=None):
    candidate = checked_candidate(root)
    target = root / OUTPUT
    config = load_config(root, "configs/captions-more-detailed-160.yaml")
    release, source = source_data(config)
    if scope == "confirmation":
        rows = scope_rows(source, read_rows(target / "confirmation-samples.jsonl"), scope)
        if max_new is not None:
            raise ValueError("Confirmation cannot be shortened")
        if list((target / "confirmation/attempts").glob("*/run.json")):
            raise ValueError("Confirmation was already attempted; no repeat/tuning")
    elif scope == "corpus":
        acceptance(root, candidate)
        marker = target / "completed.json"
        if marker.exists():
            receipt = json.loads(marker.read_text())
            if receipt["candidate_id"] != candidate["id"] or receipt["samples"] != len(source):
                raise ValueError("Completed corpus identity differs")
            for name, key in (
                ("captions.jsonl", "captions_sha256"),
                ("validation.json", "validation_sha256"),
            ):
                if checksum(target / "corpus" / name) != receipt[key]:
                    raise ValueError("Completed corpus evidence changed; revalidate before reuse")
            return {
                "scope": scope,
                "rows": receipt["samples"],
                "requested": len(source),
                "reused_completed_run": True,
            }
        integrity = json.loads((target / "integrity/before.json").read_text())
        if not integrity["passed"]:
            raise ValueError("Pre-generation raw/frozen integrity not established")
        rows = scope_rows(source, [], scope)
    else:
        raise ValueError("Unsupported production scope")
    directory = target / scope
    cache_dir = target / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfg = gguf_settings(root)
    cleaner = Cleaner.load(target / "identifier-rules.yaml")
    legacy = cached_inputs(root, candidate)
    gen_id = candidate["generation_profile"]["id"]
    attempt = (
        directory
        / "attempts"
        / (datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    )
    attempt.mkdir(parents=True, exist_ok=False)
    immutable_json(
        attempt / "run.json",
        {
            "started": now(),
            "scope": scope,
            "candidate_id": candidate["id"],
            "writer_sha256": checksum(Path(__file__)),
        },
    )
    values, pending = {}, []
    hits = {"legacy": 0, "production": 0}
    for row in rows:
        path = cache_dir / f"{identity([row['crop_sha256'], gen_id])}.json"
        if path.exists():
            value = json.loads(path.read_text())
            if validate_cache(value, row, candidate):
                values[row["sample_id"]] = {**value, "cache_origin": "production-content-cache"}
                hits["production"] += 1
                continue
        value = legacy.get(row["crop_sha256"])
        if value is not None:
            validate_cache(value, row, candidate)
            saved = {
                k: value[k]
                for k in (
                    "raw_caption",
                    "response",
                    "status",
                    "profile_id",
                    "crop_sha256",
                    "cache_origin",
                )
            }
            atomic_json(path, saved)
            values[row["sample_id"]] = saved
            hits["legacy"] += 1
        else:
            pending.append(row)

    def publish(state="partial"):
        final = []
        for row in rows:
            value = values.get(row["sample_id"])
            if value is None:
                continue
            cleaned = qwen_clean(value["raw_caption"], cleaner)
            final.append(
                {
                    **row,
                    **value,
                    **cleaned,
                    "candidate_id": candidate["id"],
                    "identifier_audit": audit(cleaned["cleaned_caption"], cleaner),
                    "cache_record": f"cache/{identity([row['crop_sha256'], gen_id])}.json",
                }
            )
        temporary = directory / "captions.tmp"
        write_rows(temporary, final)
        temporary.replace(directory / "captions.jsonl")
        atomic_json(
            directory / "state.json",
            {
                "state": state,
                "completed": len(final),
                "requested": len(rows),
                "pending": len(rows) - len(final),
                "utc": now(),
                "candidate_id": candidate["id"],
            },
        )
        return final

    publish()
    before = gpu_snapshot()
    measurements, errors = [], []
    started = time.perf_counter()
    # Scoped to this process/thread; allow display sleep without suspending a long GPU job.
    awake = ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        with DurableMonitor(attempt) as monitor:
            if pending:
                with Server(cfg, "qwen3", attempt) as server:
                    if server.props["chat_template"] != candidate["native_chat_template"]:
                        raise ValueError("Native template changed")
                    warm_row = read_rows(root / DIAGNOSTIC / "samples.jsonl")[0]
                    warm_start = time.perf_counter()
                    warm = request(
                        cfg["port"],
                        "/v1/chat/completions",
                        image_request(load_pixels(config, release, warm_row), cfg),
                    )
                    write_json(
                        attempt / "warmup.json",
                        {
                            "scored": False,
                            "sample_id": warm_row["sample_id"],
                            "seconds": time.perf_counter() - warm_start,
                            "response": warm,
                        },
                    )
                    for i, row in enumerate(pending):
                        # Recheck acceptance at the boundary before the first held-out image.
                        if row["partition"] == "test" and (
                            i == 0 or pending[i - 1]["partition"] != "test"
                        ):
                            checked_candidate(root)
                            acceptance(root, candidate)
                        cache_path = cache_dir / f"{identity([row['crop_sha256'], gen_id])}.json"
                        if cache_path.exists():
                            value = json.loads(cache_path.read_text())
                            if validate_cache(value, row, candidate):
                                values[row["sample_id"]] = {
                                    **value,
                                    "cache_origin": "same-run-exact-content",
                                }
                                continue
                        for retry in range(2):
                            begin = time.perf_counter()
                            try:
                                response = request(
                                    cfg["port"],
                                    "/v1/chat/completions",
                                    image_request(load_pixels(config, release, row), cfg),
                                )
                                value = {
                                    "raw_caption": response["choices"][0]["message"]["content"],
                                    "response": response,
                                    "status": "success",
                                    "crop_sha256": row["crop_sha256"],
                                    "profile_id": gen_id,
                                    "cache_origin": "new-production-inference",
                                }
                                validate_cache(value, row, candidate)
                                cleaned = qwen_clean(value["raw_caption"], cleaner)
                                if cleaned["quality_flags"] or audit(
                                    cleaned["cleaned_caption"], cleaner
                                ):
                                    values[row["sample_id"]] = value
                                    raise ValueError(
                                        "Unusable or residual-identifier output; "
                                        "stop without policy change"
                                    )
                                break
                            except (OSError, RuntimeError) as exc:
                                errors.append(
                                    {
                                        "sample_id": row["sample_id"],
                                        "retry": retry,
                                        "error": str(exc),
                                    }
                                )
                                if retry == 1:
                                    values[row["sample_id"]] = {
                                        "raw_caption": "",
                                        "status": "failed",
                                        "crop_sha256": row["crop_sha256"],
                                        "profile_id": gen_id,
                                        "error": str(exc),
                                        "cache_origin": "failed-production-inference",
                                    }
                                    raise
                            finally:
                                measurements.append(
                                    {
                                        "sample_id": row["sample_id"],
                                        "retry": retry,
                                        "seconds": time.perf_counter() - begin,
                                        "utc": now(),
                                    }
                                )
                                with (attempt / "measurements.jsonl").open(
                                    "a", encoding="utf-8"
                                ) as out:
                                    out.write(json.dumps(measurements[-1]) + "\n")
                        atomic_json(cache_path, value)
                        values[row["sample_id"]] = value
                        if (i + 1) % 100 == 0 or i + 1 == len(pending):
                            final = publish()
                            atomic_json(
                                attempt / "progress-costs.json",
                                {
                                    "observed_utc": now(),
                                    "wall_seconds_to_checkpoint": time.perf_counter() - started,
                                    "new_image_attempts": len(measurements),
                                    "uncached_seconds": sum(m["seconds"] for m in measurements),
                                    "gpu_total_peak_mib": max(
                                        s["used_mib"] for s in monitor.samples
                                    ),
                                    "gpu_minimum_free_mib": min(
                                        s["free_mib"] for s in monitor.samples
                                    ),
                                    "complete_attempt": False,
                                },
                            )
                            print(
                                f"{scope}: {len(final)}/{len(rows)} rows; "
                                f"new {i + 1}/{len(pending)}; "
                                f"{(time.perf_counter() - started) / 60:.1f} min",
                                flush=True,
                            )
                        if max_new is not None and i + 1 >= max_new:
                            break  # Intentional durable checkpoint, never a completion claim.
                    load_seconds = server.load_seconds
            else:
                load_seconds = 0
        final = publish("generated" if len(values) == len(rows) else "partial")
    except BaseException as exc:
        publish("stopped")
        write_json(attempt / "failure.json", {"utc": now(), "error": repr(exc), "events": errors})
        raise
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        if "monitor" in locals():
            write_rows(attempt / "gpu-samples.jsonl", monitor.samples)
        write_json(
            attempt / "costs.json",
            {
                "wall_seconds": time.perf_counter() - started,
                "utc_completed": now(),
                "cache_hits": hits,
                "new_image_attempts": len(measurements),
                "uncached_seconds": sum(m["seconds"] for m in measurements),
                "errors": errors,
                "gpu_baseline": before,
                "gpu_total_peak_mib": max((s["used_mib"] for s in monitor.samples), default=None),
                "gpu_minimum_free_mib": min((s["free_mib"] for s in monitor.samples), default=None),
                "gpu_sampling_interval_seconds": 0.5,
                "load_seconds": locals().get("load_seconds"),
                "production_accepted": scope == "corpus",
            },
        )
    return {"scope": scope, "rows": len(final), "requested": len(rows)}


def accept(root):
    candidate = checked_candidate(root)
    target = root / OUTPUT
    report = target / "confirmation/assessment.json"
    assessment = json.loads(report.read_text())
    if not assessment["operational_passed"]:
        raise ValueError("Confirmation did not permit production")
    record = {
        "candidate_id": candidate["id"],
        "confirmation_sha256": checksum(report),
        "authorization": candidate["authorization"],
        "production_accepted": True,
        "selection_basis": candidate["selection_basis"],
    }
    immutable_json(target / "acceptance.json", record)
    return record


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "confirmation", "accept", "corpus"))
    parser.add_argument("--max-new", type=int, help="Bound a corpus checkpoint/resume verification")
    args = parser.parse_args()
    root = Path.cwd()
    value = (
        lock_candidate(root)
        if args.stage == "lock"
        else accept(root)
        if args.stage == "accept"
        else run(root, args.stage, args.max_new)
    )
    print(json.dumps({k: v for k, v in value.items() if k != "preserved_checksums"}, indent=2))
