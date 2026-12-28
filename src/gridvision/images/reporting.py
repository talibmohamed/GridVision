"""Regenerate figures and metrics directly from saved validation evidence."""

import csv
import json
import os
import statistics

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from gridvision.data.common import read_rows
from gridvision.data.settings import TEAMS
from gridvision.images.models import NAMES
from gridvision.images.training import atomic_json, scores


def class_metrics(labels, predictions):
    p, r, f, n = precision_recall_fscore_support(
        labels, predictions, labels=list(range(10)), zero_division=0
    )
    cm = confusion_matrix(labels, predictions, labels=list(range(10)))
    normalized = np.divide(
        cm,
        cm.sum(1, keepdims=True),
        out=np.zeros_like(cm, dtype=float),
        where=cm.sum(1, keepdims=True) != 0,
    )
    return {
        "per_class": [
            {
                "team": team,
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(n[i]),
            }
            for i, team in enumerate(TEAMS)
        ],
        "confusion_counts": cm.tolist(),
        "confusion_row_normalized": normalized.tolist(),
    }


def rank_models(models):
    if len(models) != 2 or any(m["completed_folds"] != 3 for m in models.values()):
        return None
    best = max(m["fold_mean"]["macro_f1"] for m in models.values())
    tied = [name for name, m in models.items() if best - m["fold_mean"]["macro_f1"] <= 1e-4]
    return min(tied, key=lambda name: (models[name]["total_parameters"], name))


def figures(directory, history, class_result):
    os.environ.setdefault("MPLCONFIGDIR", str(directory / "matplotlib-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = directory / "figures"
    output.mkdir(exist_ok=True)
    if history:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        x = range(1, len(history) + 1)
        for phase in ("training", "validation"):
            axes[0].plot(x, [h[phase]["loss"] for h in history], label=phase)
            axes[1].plot(x, [h[phase]["macro_f1"] for h in history], label=phase)
        boundary = sum(h["stage"] == "head" for h in history)
        for ax, title in zip(axes, ("Weighted cross-entropy", "Macro-F1"), strict=True):
            ax.axvline(boundary + 0.5, color="gray", linestyle="--", linewidth=1)
            ax.set(xlabel="Epoch (head, then fine-tuning)", ylabel=title)
            ax.legend()
            ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(output / "learning-curves.png", dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    for ax, key, title in zip(
        axes,
        ("confusion_counts", "confusion_row_normalized"),
        ("Counts", "Recall by true class"),
        strict=True,
    ):
        values = np.asarray(class_result[key])
        heat = ax.imshow(values, cmap="Blues")
        ax.set(
            xticks=range(10),
            yticks=range(10),
            xticklabels=TEAMS,
            yticklabels=TEAMS,
            xlabel="Predicted",
            ylabel="True",
            title=title,
        )
        ax.tick_params(axis="x", labelrotation=60)
        for i in range(10):
            for j in range(10):
                ax.text(
                    j,
                    i,
                    f"{values[i, j]:.2f}" if values.dtype.kind == "f" else str(values[i, j]),
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white" if values[i, j] > values.max() * 0.55 else "black",
                )
        fig.colorbar(heat, ax=ax, shrink=0.6)
    fig.tight_layout()
    fig.savefig(output / "confusion-matrices.png", dpi=160)
    plt.close(fig)


def report(config, rows, metadata_checksums):
    directory = config.project_root / config.images.output_dir
    models, table = {}, []
    expected_ids = {r["sample_id"] for r in rows}
    for name in NAMES:
        folds, predictions = [], []
        for fold in range(3):
            target = directory / name / f"fold-{fold}"
            if not (target / "result.json").exists():
                continue
            result = json.loads((target / "result.json").read_text())
            saved_config = json.loads((target / "config.json").read_text())
            if saved_config["release"] != metadata_checksums:
                raise ValueError("Report release metadata changed")
            predicted = read_rows(target / "predictions.jsonl")
            expected = {r["sample_id"]: r for r in rows if r["fold"] == fold}
            if len(predicted) != len(expected) or {r["sample_id"] for r in predicted} != set(
                expected
            ):
                raise ValueError("Incomplete/duplicate validation predictions")
            for row in predicted:
                source = expected[row["sample_id"]]
                if (row["label"], row["fold"], row["group_id"]) != (
                    source["class_id"],
                    source["fold"],
                    source["group_id"],
                ) or row["prediction"] != int(np.argmax(row["probabilities"])):
                    raise ValueError("Prediction alignment/probability mismatch")
            labels, predicted_labels = (
                [r["label"] for r in predicted],
                [r["prediction"] for r in predicted],
            )
            computed = scores(labels, predicted_labels)
            if any(abs(computed[k] - result["metrics"][k]) > 1e-10 for k in computed):
                raise ValueError("Saved metrics cannot be reproduced")
            classes = class_metrics(labels, predicted_labels)
            atomic_json(target / "class-metrics.json", classes)
            figures(target, json.loads((target / "history.json").read_text()), classes)
            folds.append(result)
            predictions.extend(predicted)
            table.append(
                {
                    "model": name,
                    "fold": fold,
                    **computed,
                    "epochs": result["epochs"],
                    "selected_stage": result["selected_stage"],
                    "selected_epoch": result["selected_epoch"],
                    "seconds": result["training_validation_seconds"],
                }
            )
        if not folds:
            continue
        if len(folds) == 3 and (
            len(predictions) != len(expected_ids)
            or {r["sample_id"] for r in predictions} != expected_ids
        ):
            raise ValueError("OOF predictions do not cover development exactly once")
        keys = ("accuracy", "macro_f1", "balanced_accuracy")
        labels, predicted_labels = (
            [r["label"] for r in predictions],
            [r["prediction"] for r in predictions],
        )
        pooled = {**scores(labels, predicted_labels), **class_metrics(labels, predicted_labels)}
        models[name] = {
            "completed_folds": len(folds),
            "folds": folds,
            "fold_mean": {k: statistics.mean(f["metrics"][k] for f in folds) for k in keys},
            "fold_sample_std": {
                k: statistics.stdev(f["metrics"][k] for f in folds) if len(folds) > 1 else None
                for k in keys
            },
            "pooled_oof": pooled,
            "total_parameters": folds[0]["parameter_counts"]["total"],
            "total_training_validation_seconds": sum(
                f["training_validation_seconds"] for f in folds
            ),
        }
        figures(directory / name, [], pooled)
    summary = {
        "status": "completed" if len(table) == 6 else "incomplete",
        "models": models,
        "selected_model": rank_models(models),
        "test_images_accessed": False,
        "selection": "Mean fold macro-F1; within 1e-4: fewer parameters, then name",
        "undefined_metric_convention": "zero_division=0; fixed ten-class labels",
        "metadata_checksums": metadata_checksums,
    }
    atomic_json(directory / "summary.json", summary)
    if table:
        with (directory / "fold-results.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    return summary
