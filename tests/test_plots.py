import csv
import json

import pytest

from experiments import plots
from experiments.common import attention_flops

HEADER = "impl,causal,B,H,T,D,ms,tflops,peak_mem_mb,extra_mem_mb,max_abs_err_vs_ref,status,note".split(",")
B, H, D = 1, 8, 64


def _ok(impl, causal, T, ms, mem):
    tflops = attention_flops(B, H, T, D, causal) / (ms * 1e-3) / 1e12
    err = str(1e-3) if T <= 4096 else ""
    return [impl, causal, B, H, T, D, str(ms), str(tflops), str(mem), str(mem - 1.0), err, "ok", ""]


def _bad(impl, causal, T, status, note):
    return [impl, causal, B, H, T, D, "", "", "", "", "", status, note]


def _write_bench(path):
    rows = []
    for causal in (False, True):
        for T in (1024, 2048, 4096, 8192):
            rows.append(_ok("sdpa_efficient", causal, T, 0.01 * T / 1024, 20.0 * T / 1024))
            rows.append(_ok("triton", causal, T, 0.012 * T / 1024, 22.0 * T / 1024))
            rows.append(_bad("sdpa_flash", causal, T, "unavailable", "Torch was not compiled with flash attention"))
        rows.append(_ok("naive", causal, 1024, 0.1, 100.0))
        rows.append(_ok("naive", causal, 2048, 0.4, 400.0))
        rows.append(_bad("naive", causal, 4096, "oom", ""))
        rows.append(_bad("naive", causal, 8192, "skipped", "after oom at T=4096"))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)


@pytest.mark.parametrize("with_env", [True, False])
def test_plots_writes_three_pngs(results_dir, with_env):
    _write_bench(results_dir / "bench.csv")
    roof = results_dir / "roofline.json"
    roof.write_text(json.dumps({
        "bandwidth_gbs": 190.0, "bandwidth_method": "synthetic",
        "matmul_tflops": 40.0, "matmul_method": "synthetic",
        "ridge_flop_per_byte": 40.0 * 1e3 / 190.0, "gpu_name": "fake", "timestamp": "2026-01-01T00:00:00+00:00",
    }), encoding="utf-8")
    if with_env:
        (results_dir / "env.json").write_text(json.dumps({"gpu_total_mem_mb": 6140.0}), encoding="utf-8")

    assert plots.main(["--results-dir", str(results_dir), "--roofline", str(roof)]) == 0

    for name in ("time_vs_T.png", "memory_vs_T.png", "roofline.png"):
        png = results_dir / name
        assert png.exists() and png.stat().st_size > 0, name
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", name
