"""Seed helpers and explicit strict or relaxed deterministic execution."""

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, determinism: str = "relaxed") -> dict:
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2^32-1]")
    if determinism not in ("strict", "relaxed"):
        raise ValueError("determinism must be strict or relaxed")
    strict = determinism == "strict"
    if strict:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(strict)
    torch.backends.cudnn.deterministic = strict
    torch.backends.cudnn.benchmark = not strict
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return {
        "seed": seed,
        "policy": determinism,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def seeded_generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def seed_worker(worker_id: int) -> None:
    """Use with DataLoader(generator=seeded_generator(seed), worker_init_fn=seed_worker)."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
