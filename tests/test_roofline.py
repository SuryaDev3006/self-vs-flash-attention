import json

import pytest

from experiments import roofline

SPEC_KEYS = {"bandwidth_gbs", "bandwidth_method", "matmul_tflops", "matmul_method",
             "ridge_flop_per_byte", "gpu_name", "timestamp"}


@pytest.mark.cuda
def test_quick_writes_spec_json(results_dir):
    out = results_dir / "sub" / "r.json"  # parent does not exist yet: main must create it
    assert roofline.main(["--quick", "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))

    assert set(data) == SPEC_KEYS
    for k in ("bandwidth_gbs", "matmul_tflops", "ridge_flop_per_byte"):
        assert isinstance(data[k], float) and data[k] > 0, k
    assert data["ridge_flop_per_byte"] == pytest.approx(data["matmul_tflops"] * 1e3 / data["bandwidth_gbs"])
    for k in ("bandwidth_method", "matmul_method", "gpu_name", "timestamp"):
        assert isinstance(data[k], str) and data[k], k
    # --quick sizes per the brief: 64 MiB copy (or less if free/8 is smaller), N=1024, 2 warm-up, 5 reps.
    assert "N in [1024]" in data["matmul_method"] and "5 reps after 2 warm-up" in data["matmul_method"]
    assert "5 reps after 2 warm-up" in data["bandwidth_method"]


@pytest.mark.parametrize("free", [8 * 1001 + 5, 2**40])  # free/8 limit with odd->even rounding; 64 MiB cap
def test_quick_arithmetic_without_gpu(results_dir, monkeypatch, free):
    monkeypatch.setattr(roofline, "DEVICE", "cpu")
    monkeypatch.setattr(roofline, "time_ms", lambda fn, warmup, reps: 1.0)
    monkeypatch.setattr(roofline.torch.cuda, "mem_get_info", lambda: (free, 6 * 2**30))
    monkeypatch.setattr(roofline.torch.cuda, "get_device_name", lambda *a: "fake")
    out = results_dir / "r.json"
    assert roofline.main(["--quick", "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))

    size = min(64 * 2**20, free // 8) // 2 * 2  # SPEC/brief rule, in bytes
    assert data["bandwidth_gbs"] == pytest.approx(2 * size / 1e-3 / 1e9)
    N = 1024
    assert data["matmul_tflops"] == pytest.approx(2 * N**3 / 1e-3 / 1e12)
    assert data["ridge_flop_per_byte"] == pytest.approx(data["matmul_tflops"] * 1e3 / data["bandwidth_gbs"])


def test_matmul_reports_best_N(monkeypatch):
    monkeypatch.setattr(roofline, "DEVICE", "cpu")
    monkeypatch.setattr(roofline, "time_ms", lambda fn, warmup, reps: 1.0)  # equal times: larger N has more FLOPs
    tflops, method = roofline.measure_matmul([64, 128], 0, 1)
    assert tflops == pytest.approx(2 * 128**3 / 1e-3 / 1e12)
    assert "best N=128" in method
