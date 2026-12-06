"""Measured roofline: device memory bandwidth and fp16 matmul peak (docs/SPEC.md §§5-6)."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import torch

from experiments.common import time_ms

MIB = 2**20
DEVICE = "cuda"  # tests set "cpu" (with time_ms patched) to check the arithmetic without a GPU


def measure_bandwidth(cap_mib, warmup, reps):
    """GB/s of dst.copy_(src) on one fp16 tensor; bytes = 2 x size (read + write)."""
    free = torch.cuda.mem_get_info()[0]
    size = min(cap_mib * MIB, free // 8) // 2 * 2
    src = torch.randn(size // 2, device=DEVICE, dtype=torch.float16)
    dst = torch.empty_like(src)
    ms = time_ms(lambda: dst.copy_(src), warmup, reps)
    del src, dst
    torch.cuda.empty_cache()
    gbs = 2 * size / (ms * 1e-3) / 1e9
    method = (f"device-to-device fp16 copy_, {size / MIB:.1f} MiB source, bytes = 2 x size, "
              f"median of {reps} reps after {warmup} warm-up")
    return gbs, method


def measure_matmul(Ns, warmup, reps):
    """Best TFLOP/s of square fp16 a @ b over Ns; FLOPs = 2N^3."""
    results = {}
    for N in Ns:
        a = torch.randn(N, N, device=DEVICE, dtype=torch.float16)
        b = torch.randn(N, N, device=DEVICE, dtype=torch.float16)
        ms = time_ms(lambda: a @ b, warmup, reps)
        results[N] = 2 * N**3 / (ms * 1e-3) / 1e12
        del a, b
        torch.cuda.empty_cache()
    best = max(results, key=results.get)
    per_n = ", ".join(f"N={N}: {t:.2f}" for N, t in results.items())
    method = (f"square fp16 matmul, FLOPs = 2N^3, N in {list(Ns)} ({per_n} TFLOP/s), best N={best}, "
              f"median of {reps} reps after {warmup} warm-up")
    return results[best], method


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Measure bandwidth and fp16 matmul peak.")
    p.add_argument("--quick", action="store_true", help="tiny sizes, for tests only")
    p.add_argument("--out", default="results/roofline.json")
    args = p.parse_args(argv)

    if args.quick:
        cap_mib, Ns, warmup, reps = 64, [1024], 2, 5
    else:
        cap_mib, Ns, warmup, reps = 512, [4096, 8192], 5, 20

    gbs, bw_method = measure_bandwidth(cap_mib, warmup, reps)
    tflops, mm_method = measure_matmul(Ns, warmup, reps)
    data = {
        "bandwidth_gbs": float(gbs),
        "bandwidth_method": bw_method,
        "matmul_tflops": float(tflops),
        "matmul_method": mm_method,
        "ridge_flop_per_byte": float(tflops * 1e3 / gbs),
        "gpu_name": torch.cuda.get_device_name(0),
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(data, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
