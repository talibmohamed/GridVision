import pytest
import torch

from gridvision.hardware import environment_report
from gridvision.reproducibility import seed_everything

pytestmark = pytest.mark.gpu


def test_real_cuda_execution(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable; this skip does not satisfy GPU acceptance")
    report = environment_report(tmp_path, require_cuda=True)
    assert report["cuda_execution"] == "passed", report
    assert report["cuda_result"] == 1240.0
    assert report["gpu_memory_bytes"] > 0


@pytest.mark.parametrize("policy", ["strict", "relaxed"])
def test_cuda_seed_repeatability(policy):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable; this skip does not satisfy GPU acceptance")
    seed_everything(42, policy)
    first = torch.rand(32, device="cuda")
    seed_everything(42, policy)
    second = torch.rand(32, device="cuda")
    torch.cuda.synchronize()
    assert torch.equal(first, second)
