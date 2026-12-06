import csv
import json

import pytest
import torch

from experiments import bench, registry
from experiments.common import ImplUnavailable, attention_flops, make_qkv, reference_attention

HEADER = ("impl,causal,B,H,T,D,ms,tflops,peak_mem_mb,extra_mem_mb,"
          "max_abs_err_vs_ref,status,note").split(",")
ENV_KEYS = {"gpu_name", "gpu_total_mem_mb", "gpu_free_mem_mb_at_start", "torch_version",
            "torch_cuda_version", "triton_version", "python_version", "os", "driver_version",
            "import_errors", "sdpa_unavailable", "sweep", "timestamp"}
NUMERIC = ["ms", "tflops", "peak_mem_mb", "extra_mem_mb"]


def read_rows(results_dir):
    with open(results_dir / "bench.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == HEADER
    rows = [dict(zip(HEADER, r)) for r in rows[1:]]
    for r in rows:  # empty-unless-ok rule, on every row of every test
        ok = r["status"] == "ok"
        for col in NUMERIC:
            assert (r[col] != "") == ok, (col, r)
        assert (r["max_abs_err_vs_ref"] != "") == (ok and int(r["T"]) <= 4096), r
        if ok:  # tflops formula, causal halving included
            B, H, T, D = (int(r[c]) for c in "BHTD")
            want = attention_flops(B, H, T, D, r["causal"] == "True") / (float(r["ms"]) * 1e-3) / 1e12
            assert float(r["tflops"]) == pytest.approx(want, rel=1e-6), r
    return rows


def zeros(q, k, v, causal, sm_scale):
    return torch.zeros_like(q)


def raise_at(T, exc):
    def f(q, k, v, causal, sm_scale):
        if q.shape[-2] == T:
            raise exc
        return torch.zeros_like(q)
    return f


def run(results_dir, *args):
    assert bench.main(["--out-dir", str(results_dir), *args]) == 0
    return read_rows(results_dir)


@pytest.mark.cuda
def test_smoke_files(results_dir):
    rows = run(results_dir, "--smoke")
    assert rows and {r["status"] for r in rows} <= {"ok", "unavailable"}
    for r in rows:
        if r["status"] == "ok":
            assert float(r["max_abs_err_vs_ref"]) < 1e-2, r
            assert r["note"] == "", r  # unpatched: no VRAM note at smoke sizes
    env = json.loads((results_dir / "env.json").read_text(encoding="utf-8"))
    assert set(env) == ENV_KEYS
    assert env["sweep"]["Ts"] == [256, 512]
    assert (env["sweep"]["warmup"], env["sweep"]["reps"]) == (2, 5)


@pytest.mark.cuda
def test_error_value_is_vs_reference(results_dir, monkeypatch):
    # zeros output => error must equal max|reference|; catches 0.0 or out-vs-out
    monkeypatch.setitem(registry.IMPLS, "fake_zeros", zeros)
    rows = run(results_dir, "--smoke", "--impls", "fake_zeros")
    assert len(rows) == 4
    for r in rows:
        T, causal = int(r["T"]), r["causal"] == "True"
        want = reference_attention(*make_qkv(1, 8, T, 64, seed=0), causal, 0.125).abs().max().item()
        assert float(r["max_abs_err_vs_ref"]) == pytest.approx(want, rel=1e-3), r


@pytest.mark.cuda
def test_vram_note(results_dir, monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (2**20, 2**20))
    rows = run(results_dir, "--smoke", "--impls", "naive")  # naive peaks ~11 MiB > 1 MiB
    assert len(rows) == 4
    for r in rows:
        assert r["status"] == "ok" and r["note"] == "peak exceeds VRAM (sysmem fallback?)", r


@pytest.mark.cuda
def test_oom_skips_larger_T(results_dir, monkeypatch):
    monkeypatch.setitem(registry.IMPLS, "fake_oom", raise_at(512, torch.cuda.OutOfMemoryError("fake")))
    rows = run(results_dir, "--impls", "fake_oom", "--max-T", "2048")
    for causal in ("False", "True"):  # oom state resets per (impl, causal)
        got = [(r["T"], r["status"], r["note"]) for r in rows if r["causal"] == causal]
        assert got == [("256", "ok", ""), ("512", "oom", ""),
                       ("1024", "skipped", "after oom at T=512"),
                       ("2048", "skipped", "after oom at T=512")]


@pytest.mark.cuda
def test_unavailable(results_dir, monkeypatch):
    monkeypatch.setitem(registry.IMPLS, "fake_unavail", raise_at(256, ImplUnavailable("x")))
    monkeypatch.setitem(registry.IMPORT_ERRORS, "fake_missing", "ImportError: nope")
    rows = run(results_dir, "--smoke", "--impls", "fake_unavail,fake_missing")
    got = [(r["impl"], r["T"], r["status"], r["note"]) for r in rows if r["causal"] == "False"]
    assert got == [("fake_unavail", "256", "unavailable", "x"),
                   ("fake_unavail", "512", "ok", ""),  # next T is still attempted
                   ("fake_missing", "256", "unavailable", "ImportError: nope"),
                   ("fake_missing", "512", "unavailable", "ImportError: nope")]


@pytest.mark.cuda
def test_error_does_not_stop_sweep(results_dir, monkeypatch):
    monkeypatch.setitem(registry.IMPLS, "fake_err", raise_at(256, ValueError("boom")))
    monkeypatch.setitem(registry.IMPLS, "fake_ok", zeros)
    rows = run(results_dir, "--smoke", "--causal", "false", "--impls", "fake_err,fake_ok")
    got = [(r["impl"], r["T"], r["status"], r["note"]) for r in rows]
    assert got == [("fake_err", "256", "error", "ValueError: boom"),
                   ("fake_err", "512", "ok", ""),
                   ("fake_ok", "256", "ok", ""),
                   ("fake_ok", "512", "ok", "")]


@pytest.mark.cuda
def test_loop_order_and_cli_filters(results_dir, monkeypatch):
    monkeypatch.setitem(registry.IMPLS, "fake_ok", zeros)
    rows = run(results_dir, "--smoke", "--max-T", "256", "--causal", "true",
               "--impls", "fake_ok,sdpa_math,naive")
    # registry table order, not --impls order; extras after table keys
    assert [(r["impl"], r["causal"], r["T"]) for r in rows] == [
        ("naive", "True", "256"), ("sdpa_math", "True", "256"), ("fake_ok", "True", "256")]
    assert all(r[c] == v for r in rows for c, v in (("B", "1"), ("H", "8"), ("D", "64")))


def test_unknown_impl_is_argparse_error(results_dir):
    with pytest.raises(SystemExit) as e:
        bench.main(["--out-dir", str(results_dir), "--impls", "nope"])
    assert e.value.code == 2
