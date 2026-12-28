import json

import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from gridvision.runtime import run_context, smoke


def test_smoke_records_and_sequential_runs(config_factory, monkeypatch):
    # Project-local --basetemp may be nested inside a Git checkout. Explicitly
    # simulate the exported-tree case this assertion is intended to exercise.
    monkeypatch.setattr(
        "gridvision.runtime.git_metadata", lambda root: {"revision": None, "dirty": None}
    )
    config = config_factory()
    first = smoke(config, ["smoke"])
    second = smoke(config, ["smoke"])
    assert first != second
    metadata = json.loads((first / "metadata.json").read_text())
    assert metadata["status"] == "completed"
    assert metadata["smoke"] == {"device": "cpu", "result": 1240.0}
    assert metadata["reproducibility"]["policy"] == "relaxed"
    assert metadata["git"] == {"revision": None, "dirty": None}
    assert (first / "config.resolved.yaml").is_file()
    assert (first / "run.log").read_text().count("Run started") == 1
    events = EventAccumulator(str(first / "tensorboard")).Reload()
    assert events.Scalars("diagnostics/sum_of_squares")[0].value == 1240.0
    assert "run/config/text_summary" in events.Tags()["tensors"]


def test_failed_run_records_error_and_closes_resources(config_factory):
    config = config_factory()
    with pytest.raises(RuntimeError, match="test failure"):
        with run_context(config) as run:
            raise RuntimeError("test failure")
    metadata = json.loads((run.directory / "metadata.json").read_text())
    assert metadata["status"] == "failed"
    assert "test failure" in metadata["error"]
    assert not run.logger.handlers
    # Windows refuses removal of open files, so rename is a useful cleanup check.
    (run.directory / "run.log").rename(run.directory / "closed.log")


def test_requested_cuda_never_falls_back(config_factory):
    config = config_factory(device="cuda")
    with pytest.raises(RuntimeError, match="CUDA requested"):
        smoke(config)
    assert not config.run_root.exists()
