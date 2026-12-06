"""Attention sweep: writes bench.csv and env.json (docs/SPEC.md sections 4-6)."""
import argparse
import csv
import json
import math
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import torch

from experiments import registry
from experiments.common import (
    ImplUnavailable,
    attention_flops,
    make_qkv,
    reference_attention,
    time_ms,
)

HEADER = ["impl", "causal", "B", "H", "T", "D", "ms", "tflops", "peak_mem_mb",
          "extra_mem_mb", "max_abs_err_vs_ref", "status", "note"]
B, H, D = 1, 8, 64
SM_SCALE = 1 / math.sqrt(D)
TS = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
ERR_MAX_T = 4096
MIB = 2**20


def known_keys():
    """Registry table order; keys not in SPECS (e.g. test fakes) follow in insertion order."""
    known = set(registry.IMPLS) | set(registry.IMPORT_ERRORS)
    seen = [k for k, _, _ in registry.SPECS] + list(registry.IMPLS) + list(registry.IMPORT_ERRORS)
    return [k for k in dict.fromkeys(seen) if k in known]


def _measure(impl, causal, T, warmup, reps):
    """SPEC section 4 steps 1-4. Returns (ms, tflops, peak_mb, extra_mb, err); tensors die with the frame."""
    q, k, v = make_qkv(B, H, T, D, seed=0)
    base = torch.cuda.memory_allocated()
    ms = time_ms(lambda: impl(q, k, v, causal, SM_SCALE), warmup, reps)
    torch.cuda.reset_peak_memory_stats()
    out = impl(q, k, v, causal, SM_SCALE)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    err = None
    if T <= ERR_MAX_T:
        err = (out.float() - reference_attention(q, k, v, causal, SM_SCALE)).abs().max().item()
    tflops = attention_flops(B, H, T, D, causal) / (ms * 1e-3) / 1e12
    return ms, tflops, peak / MIB, (peak - base) / MIB, err


def _cell(x):
    return "" if x is None else str(float(x))


def sweep(f, keys, causals, Ts, warmup, reps):
    writer = csv.writer(f)
    writer.writerow(HEADER)
    f.flush()
    vram_mb = torch.cuda.mem_get_info()[1] / MIB
    for key in keys:
        impl = registry.IMPLS.get(key)
        for causal in causals:
            oom_at = None
            for T in Ts:
                vals, note = (None,) * 5, ""
                if impl is None:
                    status, note = "unavailable", registry.IMPORT_ERRORS[key]
                elif oom_at is not None:
                    status, note = "skipped", f"after oom at T={oom_at}"
                else:
                    try:
                        vals, status = _measure(impl, causal, T, warmup, reps), "ok"
                    except torch.cuda.OutOfMemoryError:
                        status, oom_at = "oom", T
                    except ImplUnavailable as e:
                        status, note = "unavailable", str(e)
                    except Exception as e:
                        status, note = "error", f"{type(e).__name__}: {e}"[:200]
                    torch.cuda.empty_cache()
                    if status == "ok" and vals[2] > vram_mb:
                        note = "peak exceeds VRAM (sysmem fallback?)"
                writer.writerow([key, causal, B, H, T, D, *map(_cell, vals), status, note])
                f.flush()


def _driver_version():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        return r.stdout.strip() or None
    except Exception:
        return None


def _triton_version():
    try:
        import triton
        return triton.__version__
    except Exception:
        return None


def _sdpa_unavailable():
    q, k, v = make_qkv(1, 1, 128, 64, seed=0)
    reasons = {}
    for key, fn in registry.IMPLS.items():
        if not key.startswith("sdpa_"):
            continue
        try:
            fn(q, k, v, False, 1 / math.sqrt(64))
        except ImplUnavailable as e:
            reasons[key] = str(e)
        except Exception:
            pass  # not ImplUnavailable: the sweep records it as an `error` row
    return reasons


def env_info(sweep_cfg):
    free, total = torch.cuda.mem_get_info()  # first CUDA query: before any allocation
    return {
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_total_mem_mb": total / MIB,
        "gpu_free_mem_mb_at_start": free / MIB,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "triton_version": _triton_version(),
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "driver_version": _driver_version(),
        "import_errors": dict(registry.IMPORT_ERRORS),
        "sdpa_unavailable": _sdpa_unavailable(),
        "sweep": sweep_cfg,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Sweep attention implementations over T.")
    p.add_argument("--smoke", action="store_true", help="T <= 512, warmup=2, reps=5")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--impls", help="comma-separated impl keys")
    p.add_argument("--max-T", type=int, dest="max_T")
    p.add_argument("--causal", choices=["both", "true", "false"], default="both")
    a = p.parse_args(argv)

    keys = known_keys()
    if a.impls is not None:
        wanted = a.impls.split(",")
        unknown = [k for k in wanted if k not in keys]
        if unknown:
            p.error(f"unknown impl(s) {unknown}; known: {keys}")
        keys = [k for k in keys if k in wanted]

    limits = [max(TS)] + ([512] if a.smoke else []) + ([a.max_T] if a.max_T is not None else [])
    Ts = [t for t in TS if t <= min(limits)]
    causals = {"both": [False, True], "true": [True], "false": [False]}[a.causal]
    warmup, reps = (2, 5) if a.smoke else (5, 20)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"B": B, "H": H, "D": D, "sm_scale": SM_SCALE, "Ts": Ts, "causal": causals,
           "impls": keys, "warmup": warmup, "reps": reps, "smoke": a.smoke}
    (out / "env.json").write_text(json.dumps(env_info(cfg), indent=2), encoding="utf-8")
    with open(out / "bench.csv", "w", newline="", encoding="utf-8") as f:
        sweep(f, keys, causals, Ts, warmup, reps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
