import pytest

from gridvision.captions.cleaning import Cleaner
from gridvision.captions.production import audit, scope_rows, validate_cache


def test_confirmation_rejects_test_and_bad_joins_before_decode():
    rows = [
        {"sample_id": str(i), "group_id": str(i), "partition": "development"} for i in range(20)
    ]
    assert scope_rows(rows, rows, "confirmation") == rows
    bad = [{**r} for r in rows]
    bad[0]["partition"] = "test"
    with pytest.raises(ValueError, match="Held-out"):
        scope_rows(rows, bad, "confirmation")
    bad[0]["partition"] = "development"
    bad[0]["untrusted"] = "altered"
    with pytest.raises(ValueError, match="join"):
        scope_rows(rows, bad, "confirmation")


def test_cache_requires_exact_profile_content_and_raw_response():
    row = {"crop_sha256": "pixels"}
    candidate = {"generation_profile": {"id": "fixed-policy"}}
    saved = {
        "profile_id": "fixed-policy",
        "crop_sha256": "pixels",
        "status": "success",
        "raw_caption": "A red car.",
        "response": {
            "system_fingerprint": "b13171-88405c1af",
            "choices": [{"message": {"content": "A red car."}}],
        },
    }
    assert validate_cache(saved, row, candidate)
    for modified in (
        {**saved, "profile_id": "different"},
        {**saved, "crop_sha256": "stale"},
        {**saved, "raw_caption": "Fabricated replacement"},
    ):
        with pytest.raises(ValueError):
            validate_cache(modified, row, candidate)


def test_corpus_order_preserves_membership_and_partitions():
    rows = [
        {"sample_id": "z", "partition": "test", "group_id": "held-out"},
        {"sample_id": "b", "partition": "development", "group_id": "dev"},
    ]
    result = scope_rows(rows, [], "corpus")
    assert result == [rows[1], rows[0]]
    assert rows[0]["partition"] == "test"


def test_identifier_audit_and_empty_output_are_not_silently_accepted():
    rules = {"teams": ["Ferrari"], "drivers": [], "sponsors": [], "replacement": "[identifier]"}
    cleaner = Cleaner(rules)
    assert not audit("Red body with black wings.", cleaner)
    for text in ("Ferrari red car", "Car number 18", "[identifier] car", "", "G" * 50):
        assert audit(text, cleaner)


def test_gpu_telemetry_is_durable_before_monitor_exits(tmp_path, monkeypatch):
    import json
    import time

    from gridvision.captions import production

    monkeypatch.setattr(production, "gpu_snapshot", lambda: {"used_mib": 1234, "free_mib": 6000})
    with production.DurableMonitor(tmp_path) as monitor:
        deadline = time.monotonic() + 2
        path = tmp_path / "gpu-samples.jsonl"
        while (not path.exists() or path.stat().st_size == 0) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert json.loads(path.read_text().splitlines()[0])["used_mib"] == 1234
        assert monitor.samples


def test_completed_corpus_reuses_verified_evidence_without_loading_models(tmp_path, monkeypatch):
    from gridvision.captions import production
    from gridvision.data.common import checksum, write_json, write_rows

    target = tmp_path / production.OUTPUT
    rows = [{"sample_id": "one"}]
    write_rows(target / "corpus/captions.jsonl", rows)
    write_json(target / "corpus/validation.json", {"passed": True})
    write_json(
        target / "completed.json",
        {
            "candidate_id": "fixed",
            "samples": 1,
            "captions_sha256": checksum(target / "corpus/captions.jsonl"),
            "validation_sha256": checksum(target / "corpus/validation.json"),
        },
    )
    monkeypatch.setattr(production, "checked_candidate", lambda root: {"id": "fixed"})
    monkeypatch.setattr(production, "acceptance", lambda *a: {"production_accepted": True})
    monkeypatch.setattr(production, "load_config", lambda *a: None)
    monkeypatch.setattr(production, "source_data", lambda *a: ({}, rows))
    monkeypatch.setattr(production, "Server", lambda *a: pytest.fail("No extra inference"))
    assert production.run(tmp_path, "corpus")["reused_completed_run"]
