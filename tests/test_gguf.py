"""Offline GGUF boundary, reservation and protocol tests; no model/network required."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from gridvision.captions.cleaning import Cleaner
from gridvision.captions.gguf import check_stage, image_request, sanitize
from gridvision.captions.gguf_assets import acquire, local_assets, settings
from gridvision.captions.gguf_pilot import reserve, sample_rows
from gridvision.data.common import write_json, write_rows


def test_gguf_request_contains_pixels_and_fixed_prompt_only():
    cfg = {"image_longest_edge": 768, "prompt": "Fixed instruction.", "seed": 42, "max_tokens": 128}
    image = Image.new("RGB", (16, 12), "blue")
    payload = image_request(image, cfg)
    assert payload["messages"][0]["content"][1] == {"type": "text", "text": "Fixed instruction."}
    assert payload["messages"][0]["content"][0]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )
    assert payload["temperature"] == 0 and payload["cache_prompt"] is False
    image.info["label"] = "Ferrari"
    with pytest.raises(ValueError, match="metadata-free"):
        image_request(image, cfg)


def test_gguf_sanitation_flags_without_fabricating_replacements():
    cleaner = Cleaner(
        {"teams": ["Ferrari"], "drivers": [], "sponsors": [], "replacement": "[identifier]"}
    )
    raw = "The red Ferrari has number 44. It has a black rear wing."
    out = sanitize(raw, cleaner)
    assert out["raw_caption"] == out["cleaned_caption"] == raw
    assert set(out["quality_flags"]) == {"explicit_identifier", "numeric_content"}
    assert sanitize("", cleaner)["quality_flags"] == ["empty"]


def test_gguf_missing_assets_fail_without_download(tmp_path):
    cfg = {
        "asset_root": tmp_path,
        "runtime_root": tmp_path,
        "models": {"x": {"files": [{"name": "absent.gguf"}]}},
    }
    with pytest.raises(ValueError, match="Missing local"):
        local_assets(cfg, "x")
    (tmp_path / "a.gguf").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        acquire(
            {"name": "a.gguf", "bytes": 1, "sha256": "bad"}, "https://invalid.invalid", tmp_path
        )


def test_reserved_confirmation_is_deterministic_group_disjoint_and_dev_only(tmp_path, monkeypatch):
    import gridvision.captions.gguf_pilot as module

    pilot = [
        {
            "team": str(i // 10),
            "source": "folder" if i % 10 < 5 else "detect",
            "sample_id": str(i),
            "group_id": str(i),
            "partition": "development",
        }
        for i in range(100)
    ]
    extra = [
        {
            "team": str(i // 2),
            "source": "detect" if i % 2 else "folder",
            "sample_id": f"new{i}",
            "group_id": f"new{i}",
            "partition": "development",
        }
        for i in range(20)
    ]
    (tmp_path / "uv.lock").write_text("locked")
    write_rows(tmp_path / "release/samples.jsonl", pilot + extra)
    cfg = {
        "result_root": tmp_path / "results",
        "prompt": "fixed",
        "seed": 42,
        "context_tokens": 2048,
        "max_tokens": 128,
        "image_longest_edge": 768,
        "image_min_tokens": 128,
        "image_max_tokens": 512,
    }
    monkeypatch.setattr(
        module,
        "load_config",
        lambda *a: SimpleNamespace(captioning=SimpleNamespace(release_dir=Path("release"))),
    )
    monkeypatch.setattr(
        module,
        "source_data",
        lambda *a: (
            {"id": "release"},
            pilot
            + extra
            + [{**extra[0], "sample_id": "test", "group_id": "test", "partition": "test"}],
        ),
    )
    monkeypatch.setattr(module, "read_pilot", lambda *a: ({}, pilot, {}))
    first = reserve(cfg, tmp_path)
    assert reserve(cfg, tmp_path) == first
    chosen = sample_rows(cfg, "confirmation")
    assert len(chosen) == 20 and len({r["group_id"] for r in chosen}) == 20
    assert {r["group_id"] for r in chosen}.isdisjoint(r["group_id"] for r in pilot)
    chosen[0]["partition"] = "test"
    write_rows(cfg["result_root"] / "confirmation-reserved.jsonl", chosen)
    with pytest.raises(ValueError, match="held-out"):
        sample_rows(cfg, "confirmation")


def test_gguf_protocol_rejects_tuning_and_unapproved_extension(tmp_path):
    cfg = {
        "result_root": tmp_path,
        "prompt": "fixed",
        "seed": 42,
        "context_tokens": 2048,
        "max_tokens": 128,
    }
    write_json(tmp_path / "protocol.json", {k: v for k, v in cfg.items() if k != "result_root"})
    (tmp_path / "assessability.jsonl").write_text("recorded")
    assert check_stage(cfg, "qwen3", "screen")["seed"] == 42
    with pytest.raises(ValueError, match="differ"):
        check_stage({**cfg, "prompt": "tuned"}, "qwen3", "screen")
    write_json(tmp_path / "qwen3/screen/gate.json", {"passed": False})
    with pytest.raises(ValueError, match="did not pass"):
        check_stage(cfg, "qwen3", "pilot")
    write_json(
        tmp_path / "provisional-confirmation.json", {"model": "qwen3", "production_accepted": False}
    )
    with pytest.raises(ValueError, match="Only the locked"):
        check_stage(cfg, "smol", "confirmation")


def test_gguf_settings_do_not_touch_python_lock():
    root = Path(__file__).parents[1]
    before = (root / "uv.lock").read_bytes()
    cfg = settings(root)
    assert cfg["models"]["qwen3"]["revision"] == "1cd86afb9a95c410a6038ab3b40d8b578c892266"
    assert (root / "uv.lock").read_bytes() == before
