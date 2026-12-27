from pathlib import Path

import pytest

from gridvision.captions.cleaning import Cleaner
from gridvision.captions.diagnostic import checked_rows, make_pipeline, qwen_clean, select


def test_group_sampling_and_forbidden_membership():
    rows = [
        {
            "sample_id": f"{team}-{fold}-{i}-{src}",
            "team": team,
            "fold": fold,
            "source": src,
            "group_id": f"{team}-{fold}-{i}",
            "partition": "development",
        }
        for team in ("a", "b")
        for fold in range(3)
        for i in range(6)
        for src in ("folder", "detection")
    ]
    reserved = {"a-0-0"}
    chosen = select(rows, reserved, per_team=6)
    assert chosen == select(list(reversed(rows)), reserved, per_team=6)
    assert len(chosen) == len({r["group_id"] for r in chosen}) == 12
    assert not reserved & {r["group_id"] for r in chosen}
    lookup = {r["sample_id"]: r for r in rows}
    checked_rows(chosen, lookup, reserved)
    with pytest.raises(ValueError, match="confirmation"):
        checked_rows(chosen, lookup, {chosen[0]["group_id"]})
    bad = [{**chosen[0], "partition": "test"}]
    with pytest.raises(ValueError, match="Test"):
        checked_rows(bad, lookup, reserved)


def test_minimal_global_filter_preserves_visuals_and_empty_rows():
    cleaner = Cleaner.load(Path("configs/caption-identifiers.yaml"))
    output = qwen_clean("Ferrari red body, number 18 and black wheels.", cleaner)
    assert "Ferrari" not in output["cleaned_caption"]
    assert "18" not in output["cleaned_caption"]
    assert "red body" in output["cleaned_caption"]
    assert "[identifier]" not in output["cleaned_caption"]
    assert output["raw_caption"].startswith("Ferrari")
    empty = qwen_clean("Ferrari 18", cleaner)
    assert empty["cleaned_caption"] == "" and "unusable_text" in empty["quality_flags"]


def test_vocabulary_and_idf_fitted_on_training_only():
    cfg = {
        "tfidf": {"min_df": 1, "ngram_range": [1, 2]},
        "logistic_regression": {"C": 1, "solver": "lbfgs", "max_iter": 100},
        "seed": 42,
    }
    pipeline = make_pipeline(cfg)
    pipeline.fit(["red red car", "blue car", "red wing", "blue wing"], [0, 1, 0, 1])
    before = pipeline["tfidf"].idf_.copy()
    predicted = pipeline.predict(["validationonly purple", ""])
    assert len(predicted) == 2
    assert "validationonly" not in pipeline["tfidf"].vocabulary_
    assert (pipeline["tfidf"].idf_ == before).all()


def test_completed_run_preserves_measurements_without_loading_models(tmp_path, monkeypatch):
    from gridvision.captions import diagnostic_inference as module
    from gridvision.data.common import write_json, write_rows

    output = tmp_path / "qwen3"
    rows = [{"sample_id": "selected-dev"}]
    write_rows(output / "captions.jsonl", rows)
    write_json(output / "generation.json", {"rows": 1, "uncached_seconds": 123})
    original = (output / "generation.json").read_bytes()
    monkeypatch.setattr(module, "load_selected", lambda cfg: rows)
    monkeypatch.setattr(module, "Adapter", lambda *a: pytest.fail("No model reload allowed"))
    monkeypatch.setattr(module, "Server", lambda *a: pytest.fail("No model reload allowed"))
    module.run({"root": tmp_path, "output": tmp_path}, "qwen3")
    assert (output / "generation.json").read_bytes() == original
