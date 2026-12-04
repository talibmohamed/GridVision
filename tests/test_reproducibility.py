import random

import numpy as np
import pytest
import torch

from gridvision.reproducibility import seed_everything, seed_worker, seeded_generator


@pytest.mark.parametrize("policy", ["strict", "relaxed"])
def test_repeatable_random_sequences(policy):
    def sequence(seed):
        settings = seed_everything(seed, policy)
        return settings, (random.random(), np.random.rand(), torch.rand(3))

    settings, first = sequence(42)
    _, second = sequence(42)
    _, changed = sequence(43)
    assert first[:2] == second[:2]
    assert torch.equal(first[2], second[2])
    assert first[0] != changed[0]
    assert settings["deterministic_algorithms"] == (policy == "strict")
    assert settings["cudnn_benchmark"] == (policy == "relaxed")


def test_generator_and_worker_seeds():
    assert torch.equal(
        torch.rand(4, generator=seeded_generator(42)),
        torch.rand(4, generator=seeded_generator(42)),
    )

    def worker_sample(seed):
        torch.manual_seed(seed)
        seed_worker(0)
        return random.random(), np.random.rand()

    assert worker_sample(42) == worker_sample(42)
    assert worker_sample(42) != worker_sample(43)
