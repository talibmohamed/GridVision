"""Offline synthetic caption acceptance; never load pretrained assets."""

import copy
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from gridvision.captions.cleaning import Cleaner
from gridvision.captions.inference import Adapter
from gridvision.captions.pilot import (
    choose_pilot,
    clean_pixels,
    create_pilot,
    ensure_development,
    read_pilot,
)
from gridvision.captions.pipeline import (
    atomic_json,
    authorized_selection,
    run_batches,
    validate_rows,
)
from gridvision.data.common import checksum, identity, write_json, write_rows


@pytest.fixture
def rules():
    return {
        "version": 1,
        "replacement": "[identifier]",
        "teams": ["Red Bull Racing", "Red Bull", "McLaren"],
        "drivers": ["Lewis Hamilton", "Hamilton"],
        "sponsors": ["Petronas", "Oracle"],
    }


@pytest.fixture
def caption_source(config_factory):
    from gridvision.data.settings import TEAMS

    config = config_factory(captioning={"per_stratum": 1})
    root = config.project_root
    rows = []
    for team in TEAMS:
        for source in ("folder", "detection"):
            for i in range(3):
                sid = f"{team}-{source}-{i}"
                crop = Path("crops") / f"{sid}.png"
                path = root / "data/processed/source" / crop
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (80, 40), (i * 50, 30, 120)).save(path)
                rows.append(
                    {
                        "sample_id": sid,
                        "target_id": sid,
                        "group_id": sid,
                        "parent_id": sid,
                        "team": team,
                        "source": source,
                        "crop_file": crop.as_posix(),
                        "crop_xyxy": [0, 0, 80, 40],
                        "crop_sha256": checksum(path),
                        "partition": "development",
                        "fold": i,
                    }
                )
    manifest = root / config.captioning.release_dir
    write_rows(manifest / "samples.jsonl", rows)
    write_rows(
        root / "data/processed/source/targets.jsonl",
        [{"target_id": r["target_id"], "flags": []} for r in rows],
    )
    payload = {"test": "synthetic-only"}
    record = {
        "id": identity(payload),
        "inputs": payload,
        "status": "validated",
        "artifact_root": "data/processed/source",
        "file_checksums": {
            (manifest / "samples.jsonl").relative_to(root).as_posix(): checksum(
                manifest / "samples.jsonl"
            )
        },
    }
    write_json(manifest / "release.json", record)
    return config, rows


def test_caption_settings_and_protected_destinations(config_factory):
    assert config_factory().captioning is None
    assert config_factory(captioning={}).captioning.max_new_tokens == 96
    for data in (
        {"bad": 1},
        {"per_stratum": True},
        {"max_batch_size": 8},
        {"task": "Ferrari"},
        {"work_dir": "data/raw/captions"},
        {"work_dir": "data/manifests/2e499524895fae75035d0722"},
    ):
        with pytest.raises(ValueError):
            config_factory(captioning=data)


def test_pixel_boundary_discards_metadata(tmp_path):
    path = tmp_path / "McLaren.png"
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    info.add_text("label", "McLaren")
    Image.new("RGB", (10, 10)).save(path, pnginfo=info)
    pixels = clean_pixels(path)
    assert pixels.mode == "RGB" and pixels.info == {} and not getattr(pixels, "filename", None)


def test_pilot_replay_no_test_decode_or_group_reuse(caption_source):
    config, rows = caption_source
    first = choose_pilot(rows, {}, 1, 42)
    assert first == choose_pilot(list(reversed(rows)), {}, 1, 42)
    assert len(first) == 20 and len({r["group_id"] for r in first}) == 20
    assert create_pilot(config)["samples"] == 20
    assert read_pilot(config)[1] == first
    bad = copy.deepcopy(first)
    bad[0]["partition"] = "test"
    with pytest.raises(ValueError, match="before decode"):
        ensure_development(bad)
    for row in rows:
        row["group_id"] = "same"
    with pytest.raises(ValueError, match="infeasible"):
        choose_pilot(rows, {}, 1, 42)


def test_global_cleaner_preserves_visual_detail_and_raw(rules):
    cleaner = Cleaner(rules)
    raw = "Red Bull Racing has orange bodywork, black wings and a PETRONAS logo."
    result = cleaner.clean(raw)
    assert result["raw_caption"] == raw
    assert (
        result["cleaned_caption"]
        == "[identifier] has orange bodywork, black wings and a [identifier] logo."
    )
    assert len(result["mask_matches"]) == 2
    assert cleaner.clean(result["cleaned_caption"])["cleaned_caption"] == result["cleaned_caption"]
    assert "unusable_text" in cleaner.clean("McLaren")["quality_flags"]
    changed = Cleaner({**rules, "version": 2})
    assert changed.clean(raw)["cleaning_id"] != result["cleaning_id"]


@pytest.mark.parametrize("name", ["blip-base", "florence-base", "qwen-3b"])
def test_fake_adapter_receives_only_pixels_and_fixed_instruction(monkeypatch, name):
    captured = []

    class Processor:
        tokenizer = SimpleNamespace(pad_token_id=0)

        def __call__(self, **kwargs):
            captured.append(kwargs)
            return {"input_ids": torch.tensor([[1, 2]]), "pixel_values": torch.ones((1, 3, 2, 2))}

        def batch_decode(self, outputs, **kwargs):
            return ["A red car with black wings."]

        def post_process_generation(self, text, task, image_size):
            return {task: text}

        def apply_chat_template(self, messages, **kwargs):
            return "fixed template"

    class Model:
        def generate(self, **kwargs):
            assert kwargs["input_ids"].dtype == torch.int64
            return torch.tensor([[1, 2, 3, 4]])

    original_to = torch.Tensor.to

    def cpu_to(tensor, *args, **kwargs):
        kwargs.pop("device", None)
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", cpu_to)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    adapter = Adapter.__new__(Adapter)
    adapter.name = name
    adapter.prompt = "<DETAILED_CAPTION>"
    adapter.settings = SimpleNamespace(max_new_tokens=96)
    adapter.processor = Processor()
    adapter.model = Model()
    output = adapter.generate([Image.new("RGB", (5, 5))])
    assert output[0] == ["A red car with black wings."]
    assert set(captured[0]) <= {"images", "text", "return_tensors", "padding"}
    bad = Image.new("RGB", (5, 5))
    bad.info["team"] = "Ferrari"
    with pytest.raises(ValueError, match="metadata-free"):
        adapter.generate([bad])


def test_oom_recovery_and_durable_outputs(tmp_path):
    rows = [{"sample_id": str(i)} for i in range(4)]
    saved = []

    def generate(members):
        if len(members) > 1:
            raise RuntimeError("CUDA out of memory")
        return [{**members[0], "status": "success"}]

    result, events = run_batches(rows, 4, generate, saved.extend)
    assert len(result) == len(saved) == 4 and len(events) == 3
    path = tmp_path / "cache.json"
    atomic_json(path, {"complete": True})
    (tmp_path / "cache.tmp").write_text("interrupted")
    assert json.loads(path.read_text()) == {"complete": True}


def test_independent_caption_validation_and_policy_gate(rules, caption_source):
    config, rows = caption_source
    cleaner = Cleaner(rules)
    output = [
        {
            **r,
            **cleaner.clean("A red racing car with black wings."),
            "profile_id": "p",
            "status": "success",
        }
        for r in rows
    ]
    assert validate_rows(rows, output, cleaner, "p")["valid"]
    for key, value in (
        ("profile_id", "bad"),
        ("group_id", "bad"),
        ("crop_sha256", "bad"),
        ("cleaned_caption", "changed"),
        ("status", "failed"),
    ):
        bad = copy.deepcopy(output)
        bad[0][key] = value
        with pytest.raises(ValueError):
            validate_rows(rows, bad, cleaner, "p")
    with pytest.raises(ValueError, match="coverage"):
        validate_rows(rows, output[:-1], cleaner, "p")
    with pytest.raises(ValueError, match="frozen selection"):
        authorized_selection(config, "all")


def test_missing_assets_fail_offline(caption_source):
    from gridvision.captions.assets import local_asset

    with pytest.raises(ValueError, match="prepare"):
        local_asset(caption_source[0], "blip-base")


def test_cache_cleaning_reuse_and_generation_invalidation(caption_source, rules, monkeypatch):
    import yaml

    import gridvision.captions.pipeline as pipeline
    from gridvision.captions.inference import generation_options

    config, _ = caption_source
    (config.project_root / "uv.lock").write_text("synthetic lock")
    rule_path = config.project_root / config.captioning.rules_file
    rule_path.parent.mkdir(parents=True, exist_ok=True)
    rule_path.write_text(yaml.safe_dump(rules))
    create_pilot(config)

    class FakeAdapter:
        def __init__(self, config, name):
            self.settings = config.captioning
            self.load_seconds = 0
            self.model = SimpleNamespace(parameters=lambda: [torch.ones(1)])

        def profile(self):
            return {
                "generation": generation_options(self.settings),
                "prompt": "",
                "revision": "a" * 40,
            }

        def generate(self, images):
            return (
                ["A red racing car with black wings."] * len(images),
                ["raw"] * len(images),
                {"generation_seconds": 0.001, "output_tokens": [8] * len(images)},
            )

    monkeypatch.setattr(pipeline, "Adapter", FakeAdapter)
    for name in ("synchronize", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (7 * 2**30, 8 * 2**30))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 256 * 2**20)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 300 * 2**20)
    first = pipeline.benchmark(config, "blip-base")
    assert first["success"] == 20 and first["uncached_pilot_images"] == 20
    rule_path.write_text(yaml.safe_dump({**rules, "version": 2}))
    resumed = pipeline.benchmark(config, "blip-base")
    assert resumed["cache_hits"] == 20 and resumed["uncached_pilot_images"] == 0
    changed = replace(config, captioning=replace(config.captioning, max_new_tokens=97))
    assert pipeline.benchmark(changed, "blip-base")["cache_hits"] == 0


def test_frozen_policy_rejects_changed_settings_before_decode(caption_source, rules):
    import yaml

    from gridvision.captions.pipeline import current_selection, freeze

    config, _ = caption_source
    root = config.project_root
    (root / "uv.lock").write_text("synthetic lock")
    rule_path = root / config.captioning.rules_file
    rule_path.parent.mkdir(parents=True, exist_ok=True)
    rule_path.write_text(yaml.safe_dump(rules))
    write_json(
        root / config.captioning.work_dir / "blip-base/profile.json",
        {
            "id": "p",
            "revision": "a" * 40,
            "generation": {"do_sample": False, "num_beams": 1, "max_new_tokens": 96},
            "prompt": "",
            "seed": 42,
        },
    )
    write_json(
        root / config.captioning.manifest_dir / "assets.json", {"blip-base": {"revision": "a" * 40}}
    )
    with pytest.raises(ValueError, match="user acceptance"):
        path = root / "recommendation.json"
        write_json(path, {"accepted_by": "agent"})
        freeze(config, path)
    policy = current_selection(config, "blip-base")
    path = root / "synthetic-selection.json"
    write_json(
        path,
        {
            "accepted_by": "user",
            "acceptance_reference": "SYNTHETIC TEST ONLY",
            "model": "blip-base",
            "full_generation_authorized": True,
            "frozen_policy": policy,
        },
    )
    freeze(config, path)
    assert authorized_selection(config, "all")["status"] == "frozen"
    changed = replace(config, captioning=replace(config.captioning, max_new_tokens=97))
    with pytest.raises(ValueError, match="before image decode"):
        authorized_selection(changed, "all")


def test_decoder_tokens_and_chassis_masking_preserve_visual_words(rules):
    cleaner = Cleaner({**rules, "patterns": [r"\b(?:MP4-\d+|W\d{2})\b"]})
    result = cleaner.clean("A chrome car with orange bodywork, MP4-31 and W09.<pad><pad>")
    assert (
        result["cleaned_caption"]
        == "A chrome car with orange bodywork, [identifier] and [identifier]."
    )
    assert "<pad>" in result["raw_caption"]


def test_synthetic_corpus_resume_and_actual_crop_corruption(caption_source, rules, monkeypatch):
    import yaml

    import gridvision.captions.pipeline as pipeline

    config, rows = caption_source
    root = config.project_root
    rule_path = root / config.captioning.rules_file
    rule_path.parent.mkdir(parents=True, exist_ok=True)
    rule_path.write_text(yaml.safe_dump(rules))
    # The acceptance fixture is synthetic; it does not create an actual approval record.
    selection = {"id": "synthetic-only", "model": "fake", "frozen_policy": {"profile": {"id": "p"}}}
    monkeypatch.setattr(pipeline, "authorized_selection", lambda *args: selection)
    calls = []

    class Fake:
        def __init__(self, *args):
            pass

        def generate(self, images):
            calls.extend(images)
            return ["A red racing car with black wings."] * len(images), ["raw"] * len(images), {}

    monkeypatch.setattr(pipeline, "Adapter", Fake)
    before = checksum(root / config.captioning.release_dir / "samples.jsonl")
    assert pipeline.generate_corpus(config, "all")["status"] == "complete"
    assert pipeline.validate_saved_corpus(config, "all")["valid"]
    generated = len(calls)
    assert pipeline.generate_corpus(config, "all")["status"] == "complete"
    assert len(calls) == generated
    assert checksum(root / config.captioning.release_dir / "samples.jsonl") == before
    (root / "data/processed/source" / rows[0]["crop_file"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        pipeline.validate_saved_corpus(config, "all")


@pytest.mark.gpu
@pytest.mark.parametrize("model", ["blip-base", "florence-base", "florence-large"])
def test_real_local_cuda_caption_smoke(model):
    from gridvision.captions.pilot import load_pixels, read_pilot
    from gridvision.config import load_config

    root = Path(__file__).resolve().parents[1]
    config = load_config(root, "configs/captions.yaml")
    record, rows, _ = read_pilot(config)
    assert rows[0]["partition"] == "development"
    adapter = Adapter(config, model)
    captions, _, metrics = adapter.generate([load_pixels(config, record, rows[0])])
    assert len(captions) == 1 and len(captions[0]) > 0
    assert next(adapter.model.parameters()).device.type == "cuda"
    assert metrics["generation_seconds"] > 0


def test_text_repetition_does_not_assert_image_duplication():
    from gridvision.captions.reporting import repetition

    rows = [
        {"cleaned_caption": "A red car with black wings.", "group_id": "a"},
        {"cleaned_caption": "A red car with black wings.", "group_id": "b"},
        {"cleaned_caption": "A white car on the road.", "group_id": "c"},
    ]
    result = repetition(rows)
    assert result["cross_group_repeat_families"] == 1
    assert result["cross_group_similar_text_pairs"] == 1
    assert [r["group_id"] for r in rows] == ["a", "b", "c"]


@pytest.mark.parametrize(
    "raw",
    [
        "The car is blue and black with the number 44 on the side. "
        "The driver is ready to race. It has a large rear wing.",
        "The image shows a red Ferrari car on a track. The car is red with the word "
        '"Santander" written on it. It appears to be winning.',
    ],
)
def test_visual_cleaner_preserves_colors_without_identity_shortcuts(raw):
    cleaner = Cleaner.load(Path(__file__).parents[1] / "configs/caption-visual-candidate.yaml")
    result = cleaner.clean(raw)
    text = result["cleaned_caption"]
    assert text and "[identifier]" not in text
    assert not any(c.isdigit() for c in text)
    assert "blue" in text or "red" in text
    assert "ready" not in text and "winning" not in text and "Santander" not in text
    assert cleaner.clean(text)["cleaned_caption"] == text
    assert result["raw_caption"] == raw and result["cleaning_edits"]


def test_visual_cleaner_reports_empty_and_does_not_invent_a_car():
    cleaner = Cleaner.load(Path(__file__).parents[1] / "configs/caption-visual-candidate.yaml")
    empty = cleaner.clean("The driver appears ready to race.")
    assert empty["cleaned_caption"] == "" and "unusable_text" in empty["quality_flags"]
    wrong = cleaner.clean("The image shows a red flower.")
    assert "flower" in wrong["cleaned_caption"] and "car" not in wrong["cleaned_caption"]
    assert not wrong["quality_flags"]  # Lexical validity is not semantic correctness.
