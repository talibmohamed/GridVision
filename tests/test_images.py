"""Focused offline checks for the academic CNN experiment."""

import numpy as np
import pytest
import torch
from PIL import Image

from gridvision.data.settings import TEAMS
from gridvision.images.data import CropDataset, class_weights, fold_rows, validate_rows
from gridvision.images.models import image_transforms, make_model, set_stage


def sample_rows():
    rows = []
    for fold in (0, 1, 2, None):
        for cls, team in enumerate(TEAMS):
            key = f"{fold}-{cls}"
            rows.append(
                dict(
                    sample_id=key,
                    class_id=cls,
                    team=team,
                    fold=fold,
                    partition="test" if fold is None else "development",
                    group_id=key,
                    parent_id=key,
                    crop_pixel_sha256=key,
                    image_sha256=key,
                    crop_file="missing.png",
                )
            )
    return rows


def test_folds_weights_and_heldout_guard(tmp_path):
    rows = sample_rows()
    validate_rows(rows)
    train, valid = fold_rows(rows, 1)
    assert len(train) == 20 and len(valid) == 10
    assert all(r["fold"] != 1 and r["partition"] == "development" for r in train)
    assert torch.equal(class_weights(train), torch.ones(10))
    train.extend([train[0]] * 10)
    assert class_weights(train)[0] < class_weights(train)[1]
    with pytest.raises(ValueError, match="Held-out"):
        CropDataset(rows, tmp_path, None)
    rows[10]["group_id"] = rows[0]["group_id"]
    with pytest.raises(ValueError, match="leakage"):
        validate_rows(rows)


def test_image_config_validation(config_factory):
    assert config_factory(images={}).images.batch_size == 32
    for settings in (
        {"typo": 1},
        {"batch_size": 0},
        {"head_epochs": 16},
        {"head_lr": float("nan")},
        {"output_dir": "data/processed/bad"},
    ):
        with pytest.raises(ValueError):
            config_factory(images=settings)


@pytest.mark.parametrize("name", ["resnet18", "efficientnet-b0"])
def test_model_layers_gradients_and_transforms(name):
    torch.set_num_threads(2)
    model, weights = make_model(name, pretrained=False)
    _, transform = image_transforms(weights)
    image = Image.fromarray(np.full((260, 340, 3), 100, dtype=np.uint8))
    assert torch.equal(transform(image), transform(image))
    pixels = transform(image).unsqueeze(0)
    set_stage(model, name, "head")
    frozen = {key: value.clone() for key, value in model.state_dict().items()}
    head_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert head_count == (5130 if name == "resnet18" else 12810)
    logits = model(pixels)
    assert logits.shape == (1, 10)
    logits.sum().backward()
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in frozen.items())
    model.zero_grad(set_to_none=True)
    set_stage(model, name, "finetune")
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) > head_count
    bn = {
        key: value.clone()
        for key, value in model.state_dict().items()
        if "running_" in key or "num_batches_tracked" in key
    }
    frozen = {key: p.clone() for key, p in model.named_parameters() if not p.requires_grad}
    model(pixels).sum().backward()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    optimizer.step()
    assert all(
        torch.equal(value, dict(model.named_parameters())[key]) for key, value in frozen.items()
    )
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in bn.items())


def test_stale_manifest_rejected(config_factory, tmp_path):
    from gridvision.data.common import write_json
    from gridvision.images.data import load_development

    config = config_factory(images={})
    directory = tmp_path / config.images.release_dir
    write_json(directory / "release.json", {"id": "wrong", "status": "validated"})
    with pytest.raises(ValueError, match="Incompatible"):
        load_development(config)
    write_json(
        directory / "release.json",
        {
            "id": config.images.release_id,
            "status": "validated",
            "file_checksums": {"stale.json": "wrong"},
        },
    )
    (tmp_path / "stale.json").write_text("{}")
    with pytest.raises(ValueError, match="Stale"):
        load_development(config)


def test_weighted_loss_stopping_and_ranking():
    from torch.utils.data import DataLoader, TensorDataset

    from gridvision.images.reporting import class_metrics, rank_models
    from gridvision.images.training import run_epoch, update_stopping

    logits = torch.tensor([[2.0, 0.0], [1.0, 3.0], [2.0, 1.0]])
    targets = torch.tensor([0, 1, 1])
    weights = torch.tensor([1.0, 3.0])
    expected = torch.nn.functional.cross_entropy(logits, targets, weight=weights).item()
    loader = DataLoader(TensorDataset(logits, targets), batch_size=2)
    actual, *_ = run_epoch(torch.nn.Identity(), loader, weights, "cpu")
    assert actual["loss"] == pytest.approx(expected)
    assert update_stopping(0.5, 0.4, 2, 0.001) == (0.5, 0)
    assert update_stopping(0.50001, 0.5, 0, 0.001) == (0.5, 1)
    metrics = class_metrics([0, 0, 1], [0, 1, 1])
    assert metrics["per_class"][0]["recall"] == 0.5
    assert metrics["per_class"][1]["precision"] == 0.5
    models = {
        "a": {"completed_folds": 3, "fold_mean": {"macro_f1": 0.9}, "total_parameters": 20},
        "b": {"completed_folds": 3, "fold_mean": {"macro_f1": 0.90001}, "total_parameters": 10},
    }
    assert rank_models(models) == "b"
    models["b"]["completed_folds"] = 2
    assert rank_models(models) is None


def test_epoch_resume_and_stage_transition(config_factory, tmp_path, monkeypatch):
    import logging
    from types import SimpleNamespace

    from gridvision.images import training

    class TinyCNN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = torch.nn.Conv2d(3, 4, 1)
            self.layer4 = torch.nn.Sequential(torch.nn.Conv2d(4, 4, 1), torch.nn.Dropout(0.2))
            self.fc = torch.nn.Linear(4, 10)

        def forward(self, x):
            return self.fc(self.layer4(self.stem(x)).mean((2, 3)))

    def transform(image):
        return torch.from_numpy(np.array(image).copy()).permute(2, 0, 1).float() / 255

    monkeypatch.setattr(training, "make_model", lambda name: (TinyCNN(), None))
    monkeypatch.setattr(training, "weight_record", lambda weights: {"enum": "test"})
    monkeypatch.setattr(training, "image_transforms", lambda weights: (transform, transform))
    config = config_factory(
        images={"head_epochs": 2, "finetune_epochs": 2, "patience": 5, "batch_size": 10}
    )
    (tmp_path / "uv.lock").write_text("test lock")
    rows = [r for r in sample_rows() if r["partition"] == "development"]
    for row in rows:
        row["crop_file"] = row["sample_id"] + ".png"
        Image.new("RGB", (6, 6), color=(row["class_id"] * 20, 40, 100)).save(
            tmp_path / row["crop_file"]
        )
    writer = SimpleNamespace(add_scalar=lambda *a: None, flush=lambda: None)
    run = SimpleNamespace(
        writer=writer, logger=logging.getLogger("test"), directory=tmp_path / "run", metadata={}
    )
    args = (config, run, "resnet18", 0, rows, tmp_path, {"manifest": "fixed"})
    uninterrupted = tmp_path / "uninterrupted"
    resumed = tmp_path / "resumed"
    result = training.train_fold(*args, uninterrupted, 10)
    training.train_fold(*args, resumed, 10, stop_after=1)
    training.train_fold(*args, resumed, 10, resume=True, stop_after=2)
    recovered = training.train_fold(*args, resumed, 10, resume=True)
    assert result["metrics"]["macro_f1"] == recovered["metrics"]["macro_f1"]
    a = torch.load(uninterrupted / "last.pt", weights_only=False)
    b = torch.load(resumed / "last.pt", weights_only=False)
    assert len(b["history"]) == 4
    assert all(torch.equal(value, b["model"][key]) for key, value in a["model"].items())
    assert b["stage_index"] == 1 and b["stage_done"]
    assert torch.equal(a["rng"]["loader"], b["rng"]["loader"])
    with pytest.raises(ValueError, match="Incompatible"):
        training.compatible_checkpoint(resumed / "last.pt", {"fold": 1})


def test_incomplete_report_and_figures(config_factory, tmp_path):
    from gridvision.images.reporting import class_metrics, figures, report

    config = config_factory(images={})
    directory = tmp_path / config.images.output_dir
    directory.mkdir(parents=True)
    summary = report(config, [], {})
    assert summary["status"] == "incomplete" and summary["selected_model"] is None
    figures(directory, [], class_metrics(list(range(10)), list(range(10))))
    assert (directory / "figures/confusion-matrices.png").stat().st_size > 1000
