import csv
import json
import struct

import pandas as pd
import pytest

from experiments import plots
from experiments.common import attention_flops, flash_bytes_ideal, naive_bytes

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
        rows.append(_bad("sdpa_math", causal, 1024, "error", "RuntimeError: boom"))
        rows.append(_ok("sdpa_math", causal, 2048, 0.3, 300.0))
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

    sizes = {"time_vs_T.png": plots.VS_T_FIGSIZE, "memory_vs_T.png": plots.VS_T_FIGSIZE,
             "roofline.png": plots.ROOFLINE_FIGSIZE}
    for name, (w_in, h_in) in sizes.items():
        png = (results_dir / name).read_bytes()
        assert png[:8] == b"\x89PNG\r\n\x1a\n", name
        width, height = struct.unpack(">II", png[16:24])  # IHDR chunk
        assert (width, height) == (round(w_in * 150), round(h_in * 150)), name  # SPEC: 150 dpi


def test_roofline_points_use_common_formulas():
    Bq, Hq, Dq = 2, 3, 32  # not the sweep values, so hard-coded B/H/D would fail
    rows = [  # impl, causal, T, tflops, status
        ("naive", False, 2048, 1.0, "ok"),
        ("sdpa_math", False, 4096, 2.0, "ok"),
        ("triton", False, 8192, 3.0, "ok"),
        ("sdpa_efficient", False, 2048, 4.0, "ok"),
        ("triton", True, 2048, 5.0, "ok"),             # causal: excluded
        ("naive", False, 1024, 6.0, "ok"),             # T not in {2048, 4096, 8192}: excluded
        ("triton", False, 4096, float("nan"), "oom"),  # not ok: excluded
    ]
    df = pd.DataFrame([dict(impl=i, causal=c, B=Bq, H=Hq, T=T, D=Dq, tflops=t, status=s)
                       for i, c, T, t, s in rows])

    def ai(T, nbytes):  # x = non-causal FLOPs / bytes, per SPEC §3 and the brief
        return attention_flops(Bq, Hq, T, Dq, False) / nbytes(Bq, Hq, T, Dq)

    expected = {
        ("naive", 2048): (ai(2048, naive_bytes), 1.0),
        ("sdpa_math", 4096): (ai(4096, naive_bytes), 2.0),
        ("triton", 8192): (ai(8192, flash_bytes_ideal), 3.0),
        ("sdpa_efficient", 2048): (ai(2048, flash_bytes_ideal), 4.0),
    }
    got = {(impl, T): (x, y) for impl, T, x, y in plots.roofline_points(df)}
    assert got.keys() == expected.keys()
    for k, (x, y) in expected.items():
        assert got[k] == (pytest.approx(x), pytest.approx(y)), k


def test_status_markers_inside_panel_T_range():
    # Only ok row is at T=1024; oom/unavailable sit at larger T. The panel must still span them.
    df = pd.DataFrame([
        dict(impl="naive", causal=False, T=1024, ms=0.1, status="ok"),
        dict(impl="naive", causal=False, T=32768, ms=float("nan"), status="oom"),
        dict(impl="sdpa_flash", causal=True, T=16384, ms=float("nan"), status="unavailable"),
    ])
    fig = plots._vs_T_figure(df, "ms", "time (ms)", "Time")
    for ax in fig.axes:
        lo, hi = ax.get_xlim()
        assert lo < 1024 and hi > 32768
    plots.plt.close(fig)
