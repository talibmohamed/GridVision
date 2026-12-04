from gridvision.hardware import environment_report


def test_cpu_inspection_is_not_gpu_verification(tmp_path):
    report = environment_report(tmp_path)
    assert report["cuda_available"] is False
    assert report["cuda_execution"] == "not_requested"
    assert report["python"].startswith("3.12.")
    assert report["torchvision"]


def test_required_cuda_fails_without_fallback(tmp_path):
    report = environment_report(tmp_path, require_cuda=True)
    assert report["cuda_execution"] == "failed"
    assert "CUDA unavailable" in report["error"]
    assert report["cuda_result"] is None
