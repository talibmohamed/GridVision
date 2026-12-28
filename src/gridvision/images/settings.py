"""The deliberately small image experiment recipe."""

import math
from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class ImageSettings:
    release_dir: str = "data/manifests/2e499524895fae75035d0722"
    release_id: str = "2e499524895fae75035d0722"
    output_dir: str = "results/image-classifiers/baseline-v1"
    batch_size: int = 32
    head_epochs: int = 15
    finetune_epochs: int = 15
    patience: int = 3
    min_delta: float = 1e-4
    head_lr: float = 1e-3
    finetune_head_lr: float = 1e-4
    backbone_lr: float = 1e-5
    weight_decay: float = 1e-4
    progress_batches: int = 50
    amp_init_scale: float = 1024.0

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or data.keys() - {f.name for f in fields(cls)}:
            raise ValueError("images must be a mapping with known image settings")
        result = cls(**data)
        for key in ("batch_size", "head_epochs", "finetune_epochs", "patience", "progress_batches"):
            value = getattr(result, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"images.{key} must be a positive integer")
        if max(result.head_epochs, result.finetune_epochs) > 15:
            raise ValueError("images stage epochs cannot exceed 15")
        for key in (
            "min_delta",
            "head_lr",
            "finetune_head_lr",
            "backbone_lr",
            "weight_decay",
            "amp_init_scale",
        ):
            value = getattr(result, key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"images.{key} must be finite and nonnegative")
        for key in ("release_dir", "release_id", "output_dir"):
            if not isinstance(getattr(result, key), str) or not getattr(result, key):
                raise ValueError(f"images.{key} must be a nonempty string")
        return result
