"""Bounded local GGUF image benchmark. No full-corpus execution entry point."""

import base64
import io
import json
import os
import re
import socket
import subprocess
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from gridvision.captions.cleaning import Cleaner
from gridvision.captions.gguf_assets import gpu_snapshot, local_assets, settings, sha256
from gridvision.captions.gguf_pilot import sample_rows
from gridvision.captions.pilot import ensure_development, load_pixels, source_data
from gridvision.config import load_config
from gridvision.data.common import identity, write_json, write_rows


def sanitize(raw, cleaner):
    text = unicodedata.normalize("NFKC", raw)
    text = re.sub(r"</?(?:pad|s)>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Detection only: no class-conditioned replacement or semantic rewriting.
    audit = cleaner.clean(text)
    flags = []
    if not text:
        flags.append("empty")
    if audit["mask_matches"]:
        flags.append("explicit_identifier")
    if re.search(r"\d|\bnumber\s+\w+", text, re.I):
        flags.append("numeric_content")
    if "[identifier]" in text:
        flags.append("placeholder")
    if re.search(r"\b(?:logo|sponsor|brand)(?:s)?\b", text, re.I):
        flags.append("logo_or_brand_mention")
    return {
        "raw_caption": raw,
        "cleaned_caption": text,
        "quality_flags": flags,
        "identifier_matches": audit["mask_matches"],
        "sentence_count_proxy": len(re.findall(r"[^.!?]+[.!?]|[^.!?]+$", text)),
    }


def image_request(image, cfg):
    if image.mode != "RGB" or image.info or getattr(image, "filename", None):
        raise ValueError("Only metadata-free RGB pixels may enter the model boundary")
    image = image.copy()
    image.thumbnail((cfg["image_longest_edge"], cfg["image_longest_edge"]))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,"
                            + base64.b64encode(output.getvalue()).decode()
                        },
                    },
                    {"type": "text", "text": cfg["prompt"]},
                ],
            }
        ],
        "temperature": 0,
        "seed": cfg["seed"],
        "max_tokens": cfg["max_tokens"],
        "cache_prompt": False,
        "stream": False,
    }


def request(port, route, payload=None, timeout=180):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{route}", data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


class Monitor:
    def __init__(self):
        self.samples, self.errors = [], []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.stop.is_set():
            try:
                self.samples.append({"time": time.perf_counter(), **gpu_snapshot()})
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                self.errors.append(str(exc))
            self.stop.wait(0.5)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=10)


class Server:
    def __init__(self, cfg, model, directory):
        self.cfg, self.model, self.directory = cfg, model, directory
        self.process, self.log = None, None

    def __enter__(self):
        cfg = self.cfg
        exe, pair = local_assets(cfg, self.model)
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", cfg["port"])) == 0:
                raise RuntimeError("Configured local benchmark port is already in use")
        self.arguments = [
            str(exe),
            "--model",
            str(pair[0]),
            "--mmproj",
            str(pair[1]),
            "--host",
            "127.0.0.1",
            "--port",
            str(cfg["port"]),
            "--ctx-size",
            str(cfg["context_tokens"]),
            "--parallel",
            "1",
            "--n-gpu-layers",
            "99",
            "--fit",
            "off",
            "--cache-type-k",
            "f16",
            "--cache-type-v",
            "f16",
            "--batch-size",
            "512",
            "--ubatch-size",
            "128",
            "--no-cache-prompt",
            "--no-webui",
            "--offline",
            "--metrics",
            "--mmproj-offload",
            "--verbosity",
            "5",
        ]
        if self.model.startswith("qwen"):
            self.arguments += [
                "--image-min-tokens",
                str(cfg["image_min_tokens"]),
                "--image-max-tokens",
                str(cfg["image_max_tokens"]),
            ]
        self.directory.mkdir(parents=True, exist_ok=True)
        self.log = (self.directory / "server.log").open("w", encoding="utf-8")
        env = dict(os.environ)
        env["PATH"] = str(cfg["runtime_root"]) + os.pathsep + env.get("PATH", "")
        started = time.perf_counter()
        self.process = subprocess.Popen(
            self.arguments,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            cwd=cfg["runtime_root"],
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            while time.perf_counter() - started < 180:
                if self.process.poll() is not None:
                    raise RuntimeError(
                        f"llama-server exited {self.process.returncode}; see server.log"
                    )
                try:
                    request(cfg["port"], "/health", timeout=2)
                    break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(0.3)
            else:
                raise RuntimeError("Portable model load timed out")
            self.load_seconds = time.perf_counter() - started
            self.props = request(cfg["port"], "/props")
            write_json(self.directory / "server-properties.json", self.props)
            log_text = (self.directory / "server.log").read_text(encoding="utf-8")
            offload = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log_text)
            if not offload or offload[1] != offload[2] or "CUDA0" not in log_text:
                raise RuntimeError("Full CUDA text offload not established by backend logs")
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *args):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=20)
        if self.log is not None:
            self.log.close()


def check_stage(cfg, model, stage):
    protocol = json.loads((cfg["result_root"] / "protocol.json").read_text())
    if any(cfg[k] != protocol[k] for k in ("prompt", "seed", "context_tokens", "max_tokens")):
        raise ValueError("Settings differ from the frozen benchmark protocol")
    if not (cfg["result_root"] / "assessability.jsonl").exists():
        raise ValueError("Image-only pilot assessability must be recorded before inference")
    if stage == "pilot":
        gate = json.loads((cfg["result_root"] / model / "screen" / "gate.json").read_text())
        if not gate["passed"]:
            raise ValueError("Candidate did not pass the screen")
        extended = [p for p in cfg["result_root"].glob("*/pilot/profile.json")]
        if len(extended) >= 2 and not (cfg["result_root"] / model / "pilot/profile.json").exists():
            raise ValueError("At most two candidates may extend to the pilot")
    if stage == "confirmation":
        selection = json.loads((cfg["result_root"] / "provisional-confirmation.json").read_text())
        if selection["model"] != model or selection.get("production_accepted") is not False:
            raise ValueError("Only the locked provisional confirmation winner is permitted")
        attempts = list(cfg["result_root"].glob("*/confirmation/profile.json"))
        if attempts:
            raise ValueError("Only one confirmation attempt is authorized")
        if not (cfg["result_root"] / "confirmation-assessability.jsonl").exists():
            raise ValueError("Confirmation assessability required before its model outputs")
    return protocol


def benchmark(cfg, root, model, stage):
    if stage not in ("screen", "pilot", "confirmation"):
        raise ValueError("No full/test scope is supported")
    protocol = check_stage(cfg, model, stage)
    rows = sample_rows(cfg, stage)
    ensure_development(rows)  # Reject held-out before decoding any pixels.
    config = load_config(root, "configs/captions-more-detailed-160.yaml")
    source, _ = source_data(config)
    cleaner = Cleaner.load(Path(root) / "configs/caption-identifiers.yaml")
    destination = cfg["result_root"] / model / stage
    assets = json.loads((cfg["result_root"] / model / "assets.json").read_text())
    profile = {
        "protocol_id": protocol["id"],
        "model": model,
        "model_assets": cfg["models"][model],
        "runtime": cfg["runtime"],
        "runtime_binaries": assets["binaries"],
        "generation": {
            "seed": 42,
            "temperature": 0,
            "max_tokens": 128,
            "context_tokens": 2048,
            "image_batch": 1,
            "kv_dtype": "f16",
        },
        "prompt": cfg["prompt"],
        "image_longest_edge": cfg["image_longest_edge"],
        "image_token_bounds": [cfg["image_min_tokens"], cfg["image_max_tokens"]],
        "adapter_sha256": sha256(Path(__file__)),
        "lock_sha256": sha256(Path(root) / "uv.lock"),
        "sanitation": "nfkc-control-whitespace-only; violations flagged, not rewritten",
        "audit_rules_sha256": sha256(Path(root) / "configs/caption-identifiers.yaml"),
    }
    profile["id"] = identity(profile)
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "profile.json").exists():
        if json.loads((destination / "profile.json").read_text()) != profile:
            raise ValueError("Existing stage has an incompatible profile")
    write_json(destination / "profile.json", profile)
    cache = cfg["result_root"] / model / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    completed, timings = [], []
    baseline = gpu_snapshot()
    started = time.perf_counter()
    try:
        with Monitor() as monitor, Server(cfg, model, destination) as server:
            # One explicit unscored warm-up; its result is not used as a quality observation.
            warm_start = time.perf_counter()
            warm = request(
                cfg["port"],
                "/v1/chat/completions",
                image_request(load_pixels(config, source, rows[0]), cfg),
            )
            write_json(
                destination / "warmup.json",
                {"response": warm, "seconds": time.perf_counter() - warm_start, "scored": False},
            )
            for i, row in enumerate(rows):
                key = identity([row["crop_sha256"], profile["id"]])
                path = cache / f"{key}.json"
                hit = path.exists()
                begin = time.perf_counter()
                if hit:
                    saved = json.loads(path.read_text())
                    if saved["profile_id"] != profile["id"]:
                        raise ValueError("Incompatible cache record")
                else:
                    payload = image_request(load_pixels(config, source, row), cfg)
                    response = request(cfg["port"], "/v1/chat/completions", payload)
                    raw = response["choices"][0]["message"]["content"]
                    saved = {
                        **sanitize(raw, cleaner),
                        "profile_id": profile["id"],
                        "crop_sha256": row["crop_sha256"],
                        "response": response,
                    }
                    temporary = path.with_suffix(".tmp")
                    write_json(temporary, saved)
                    temporary.replace(path)
                end = time.perf_counter()
                completed.append({**row, **saved, "cache_hit": hit, "status": "success"})
                timings.append(
                    {
                        "sample_id": row["sample_id"],
                        "cache_hit": hit,
                        "seconds": end - begin,
                        "start": begin,
                        "end": end,
                        "server_timings": saved["response"].get("timings"),
                        "usage": saved["response"].get("usage"),
                    }
                )
                write_rows(destination / "captions.jsonl", completed)
                write_rows(destination / "measurements.jsonl", timings)
                print(
                    f"{model} {stage} {i + 1}/{len(rows)} {end - begin:.2f}s cache={hit}",
                    flush=True,
                )
            load_seconds = server.load_seconds
        write_rows(destination / "gpu-samples.jsonl", monitor.samples)
        measured = [t["seconds"] for t in timings if not t["cache_hit"]]
        peak = max(s["used_mib"] for s in monitor.samples)
        free = min(s["free_mib"] for s in monitor.samples)
        result = {
            "model": model,
            "stage": stage,
            "samples": len(completed),
            "inference_success": len(completed),
            "cache_hits": len(timings) - len(measured),
            "uncached_seconds": sum(measured),
            "uncached_images_per_second": len(measured) / sum(measured) if measured else None,
            "load_seconds": load_seconds,
            "total_wall_seconds": time.perf_counter() - started,
            "gpu_baseline": baseline,
            "peak_total_gpu_used_mib": peak,
            "peak_increment_above_baseline_mib": peak - baseline["used_mib"],
            "minimum_free_gpu_mib": free,
            "headroom_passed": free >= 512,
            "gpu_sampling_interval_seconds": 0.5,
            "telemetry_errors": monitor.errors,
            "utc_completed": datetime.now(UTC).isoformat(),
            "profile_id": profile["id"],
            "production_accepted": False,
        }
        write_json(destination / "benchmark.json", result)
        return result
    except BaseException as exc:
        write_json(
            destination / "failure.json",
            {
                "error": str(exc),
                "saved_rows": len(completed),
                "wall_seconds": time.perf_counter() - started,
                "profile_id": profile["id"],
            },
        )
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "pilot", "confirmation"))
    parser.add_argument("--model", choices=("qwen3", "qwen25", "smol"), required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(json.dumps(benchmark(settings(args.root), args.root, args.model, args.stage), indent=2))
