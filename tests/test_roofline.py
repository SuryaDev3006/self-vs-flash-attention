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
