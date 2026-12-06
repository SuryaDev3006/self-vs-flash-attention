# FlashAttention vs naive attention on a measured roofline (RTX 4050 Laptop, 6 GB)

This project measures how much faster and more memory-efficient tiled FlashAttention-style kernels are than naive attention on a 6 GB laptop GPU. It places each implementation on the GPU's measured memory-bandwidth and compute roofline.

## Headline result

Forward pass, fp16, B=1, H=8, D=64.

- **Memory is the decisive difference.** Naive attention materialises the T×T score matrices. It needs **2.0 GiB** of extra memory at T=8192 and over-runs the 6 GB card at T=16384, whose S and P alone take 8 GiB.
- **The tiled kernels need only their output buffer:** 16 MiB of extra memory at T=16384. That is the Triton FlashAttention-2 kernel and PyTorch's memory-efficient SDPA. Both run up to T=32768 in **136 MiB** total.
- **Speed at T=4096:**
  - sdpa_efficient is **5.9×** (non-causal) and **16×** (causal) faster than naive;
  - the Triton kernel is **19.5×** faster on causal attention, because it skips blocks above the diagonal;
  - PyTorch's `sdpa_math` backend is about 2.5× *slower* than naive.
- **Roofline:** the measured ridge is 155 FLOP/byte, from 151 GB/s and 23.4 TFLOP/s fp16. Naive and `sdpa_math` sit on the memory-bound side at about 31 FLOP/byte. The tiled kernels sit on the compute-bound side, where the Triton kernel reaches **19–22 TFLOP/s**, which is 80–95% of the measured matmul peak.
- **Caveats** (details in [docs/RESULTS.md](docs/RESULTS.md)):
  - this torch build has no `sdpa_flash` backend;
  - the run used the Balanced power plan with sysmem fallback active;
  - some mid-T non-causal timings did not repeat within 5%.

## Figures

![Time vs T](docs/figures/time_vs_T.png)
![Peak memory vs T](docs/figures/memory_vs_T.png)
![Roofline](docs/figures/roofline.png)

## Implementations

| key | what it is |
|---|---|
| `naive` | explicit fp16 Q·Kᵀ → softmax → ·V; materialises T×T |
| `sdpa_flash` | `F.scaled_dot_product_attention` forced to the FlashAttention backend (unavailable in the Windows torch 2.10 wheel) |
| `sdpa_efficient` | SDPA forced to the memory-efficient backend |
| `sdpa_math` | SDPA forced to the math (reference) backend |
| `triton` | forward-only FlashAttention-2 kernel in Triton, adapted from Triton's fused-attention tutorial (`src/experiments/attn_triton.py`) |

## How to reproduce

You need Windows, an NVIDIA GPU, and Python 3.13 with the packages in `requirements.txt`: torch 2.10 (cu128) and triton-windows 3.6. Run from the repo root in Git Bash:

```bash
PY=.venv/Scripts/python.exe
$PY -m pytest                                                            # 64 tests
PYTHONPATH=src $PY -m experiments.roofline                               # results/roofline.json
PYTHONPATH=src $PY -m experiments.bench                                  # results/bench.csv, env.json (~3 min)
PYTHONPATH=src $PY -m experiments.roofline --out results/roofline_after.json
PYTHONPATH=src $PY -m experiments.plots                                  # results/*.png
```

For clean numbers:
- use the best-performance power mode;
- close other GPU apps;
- set "CUDA – Sysmem Fallback Policy: Prefer No Sysmem Fallback" for the venv's `python.exe`.

## More

- Full results, the sanity checks and the limitations: [docs/RESULTS.md](docs/RESULTS.md)
- Contract and design: [docs/SPEC.md](docs/SPEC.md), [docs/PLAN.md](docs/PLAN.md)
