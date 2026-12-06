# RESULTS: FlashAttention vs naive attention on a measured roofline

All numbers come from `results/` (run of 2026-12-06, 22:53–22:57 +05:30) and nothing was rerun to write this report.
The two §10 repeatability reruns (`results/rerun1/`, `results/rerun2/`) were part of the run itself.
Units: `*_mb` = MiB, GB/s = 10⁹ B/s, TFLOP/s = 10¹² FLOP/s.

> **Read this first: this run has three known problems.** See §9 and §10.
> 1. **Sysmem fallback was active**, even though the policy was reported as set. Naive at T=16384 ran with an 8.1–8.3 GiB peak on a 6 GiB GPU, instead of running out of memory.
> 2. **GPU clocks varied during the sweep.** The run used the Balanced power plan with other GPU apps open. The non-causal Triton times at T=1024–4096 are 3–3.5× slower than a rerun.
> 3. **No predictions were recorded** before the run.
>
> The memory results and the accuracy results are solid. The time results at T ≥ 8192, and every causal time at T ≥ 2048, are consistent. Mid-T non-causal times should be read with the rerun values next to them.

## 1. Setup (from `env.json`)

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, 6140.5 MiB total, **5080.0 MiB free at start** |
| Driver | 621.24 |
| Software | torch 2.10.0+cu128 (CUDA 12.8), triton 3.6.0, Python 3.13.2, Windows-11-10.0.26300 |
| Sweep | B=1, H=8, D=64, sm_scale=0.125, fp16; T ∈ {256 … 32768}; causal ∈ {False, True}; warm-up 5, reps 20 (median) |
| Implementations | naive, sdpa_flash, sdpa_efficient, sdpa_math, triton (`import_errors` is empty) |
| Conditions | Balanced power plan, on mains power. Steam, two browsers, VS Code and NVIDIA Overlay were open (809 MiB VRAM in use before the run). |

## 2. Measured bandwidth and matmul peak

| | before sweep (`roofline.json`) | after sweep (`roofline_after.json`) | drift | spec / derived |
|---|---|---|---|---|
| Bandwidth (D2D copy, 512 MiB) | **151.0 GB/s** | 173.4 GB/s | **+14.8%** | 192 GB/s ¹ |
| fp16 matmul, best of N=4096/8192 | **23.38 TFLOP/s** (N=4096) | 24.18 TFLOP/s (N=4096) | +3.4% | ≈ 24.3 TFLOP/s ² |
| Ridge point | **154.8 FLOP/byte** | 139.5 FLOP/byte | | |

¹ 6 GB GDDR6, 96-bit bus at 16 Gbps, giving 192 GB/s ([LaptopMedia, RTX 4050 Laptop](https://laptopmedia.com/ca/video-card/nvidia-geforce-rtx-4050-laptop/), [NVIDIA laptop comparison](https://www.nvidia.com/en-us/geforce/laptops/compare/)).
Copy bandwidth reached 79% (before) and 90% (after) of that figure.

² **This is derived, not published.** NVIDIA lists 194 "AI TOPS" for this GPU ([NVIDIA laptop comparison](https://www.nvidia.com/en-us/geforce/laptops/compare/)). The derivation assumes that figure is FP8 with sparsity. Halving three times (for dense, for FP16, and for FP32 accumulation on GeForce Ada) gives ≈ 24.3 TFLOP/s.
The measured 23.4–24.2 TFLOP/s is consistent with this, but the assumptions are not confirmed by an NVIDIA document.

**Drift.** Bandwidth differs by more than 10% between the two measurements, which PLAN §9 says to record. It went **up**, not down, so this is not throttling during the sweep. The likely cause is that the first measurement started while the GPU was still coming up from idle; it was in P8 at 210 MHz just before the run. This is unconfirmed.
This report uses the **before** values (151.0 GB/s, 23.38 TFLOP/s, ridge 154.8), as `plots.py` does.

## 3. Time and memory at T = 1k, 4k, 8k, 16k

`sdpa_flash` is unavailable at every T (§6), so it is left out of these tables. A dash means the run was `oom` or `skipped`.

**Time, ms (median of 20).** Values marked ‡ disagree with the §10 rerun by more than 5%. Rerun values are in §9.

| impl | non-causal 1k | 4k | 8k | 16k | causal 1k | 4k | 8k | 16k |
|---|---|---|---|---|---|---|---|---|
| naive | 0.443 | 10.98 | 37.22 | 808.2 † | 0.866 | 17.37 | 67.22 | 4268 † |
| sdpa_efficient | 0.134 ‡ | 1.865 ‡ | 7.603 ‡ | 32.50 | 0.104 | 1.080 | 3.976 | 16.81 |
| sdpa_math | 1.910 | 29.89 | 121.1 | — | 2.444 | 40.01 | 176.4 | — |
| triton | 0.346 ‡ | 5.720 ‡ | 7.373 ‡ | 27.91 | 0.072 ‡ | 0.889 | 3.133 | 13.38 |

† The run spilled into system RAM (sysmem fallback). The time is not a valid VRAM measurement.

**Peak memory, `peak_mem_mb`** (this includes the inputs, which take 3 MiB at 1k and 48 MiB at 16k):

| impl | non-causal 1k | 4k | 8k | 16k | causal 1k | 4k | 8k | 16k |
|---|---|---|---|---|---|---|---|---|
| naive | 44.1 | 536.1 | 2088.1 | 8264.1 † | 45.1 | 552.1 | 2152.1 | 8520.1 † |
| sdpa_efficient | 12.1 | 24.1 | 40.1 | 72.1 | 12.1 | 24.1 | 40.1 | 72.1 |
| sdpa_math | 91.1 | 1204.2 | 4704.2 | — | 95.1 | 1268.2 | 4960.2 | — |
| triton | 12.1 | 24.1 | 40.1 | 72.1 | 12.1 | 24.1 | 40.1 | 72.1 |

**Memory the attention itself needs, `extra_mem_mb`:**

| impl | non-causal 1k | 4k | 8k | 16k | causal 1k | 4k | 8k | 16k |
|---|---|---|---|---|---|---|---|---|
| naive | 33.0 | 516.0 | 2056.0 | 8208.0 † | 34.0 | 532.0 | 2120.0 | 8464.0 † |
| sdpa_efficient | 1.0 | 4.0 | 8.0 | 16.0 | 1.0 | 4.0 | 8.0 | 16.0 |
| sdpa_math | 80.0 | 1184.0 | 4672.1 | — | 84.0 | 1248.0 | 4928.1 | — |
| triton | 1.0 | 4.0 | 8.0 | 16.0 | 1.0 | 4.0 | 8.0 | 16.0 |

For the flash-type implementations, `extra_mem_mb` is exactly the size of the output tensor (B·H·T·D·2 bytes). That means no T×T buffer is ever allocated.

## 4. First out-of-memory T

Free memory at the start of the sweep: **5080.0 MiB**.

| impl | non-causal | causal | Notes |
|---|---|---|---|
| naive | 32768 | 32768 | Should have run out at 16384; it ran there only through sysmem fallback (§9). |
| sdpa_math | 16384 | 16384 | T=32768 was `skipped` |
| sdpa_efficient | none (ran to 32768) | none | 136.1 MiB peak at 32768 |
| triton | none (ran to 32768) | none | 136.1 MiB peak at 32768 |
| sdpa_flash | — | — | unavailable |

## 5. Speed-up over naive at T = 4096

| impl | non-causal (sweep) | causal (sweep) |
|---|---|---|
| sdpa_efficient | **5.89×** | **16.1×** |
| triton | 1.92× ‡ (6.67× using the rerun's 1.647 ms) | **19.5×** |
| sdpa_math | 0.37× (slower) | 0.43× (slower) |

‡ The sweep's non-causal Triton time at 4k is 3.5× slower than its rerun (§9). The rerun figure divides the sweep's naive time by the rerun's Triton time, so it mixes two runs.

## 6. SDPA backends unavailable on this build

| backend | reason (from `env.json` → `sdpa_unavailable`) |
|---|---|
| `sdpa_flash` (`SDPBackend.FLASH_ATTENTION`) | "Torch was not compiled with flash attention." The Windows wheel of torch 2.10.0+cu128 ships without the FlashAttention-2 kernel. |

`sdpa_efficient` (the memory-efficient, xFormers-style tiled kernel) and `sdpa_math` both worked. Because sdpa_flash is missing, the FlashAttention-2 comparison on this machine rests on the **Triton kernel**, with sdpa_efficient as a second tiled implementation.

## 7. Roofline placement

Ridge = **154.8 FLOP/byte** (before values; 139.5 using the after values). The points are non-causal runs at T = 2048, 4096 and 8192.

| impl | arithmetic intensity (FLOP/byte) | achieved TFLOP/s | side | fraction of the roof at that intensity |
|---|---|---|---|---|
| naive | 31.0–31.8 (`naive_bytes`) | 3.13–3.69 | **memory** | 66–77% of 151 GB/s × AI |
| sdpa_math | 31.0–31.8 (`naive_bytes`) | 1.13–1.15 | **memory** | ≈ 24% |
| sdpa_efficient | 1024–4096 (`flash_bytes_ideal` = T/2) | 18.1–18.5 | **compute** | 77–79% of 23.38 |
| triton | 1024–4096 (`flash_bytes_ideal`) | 6.0, 6.5 ‡, 18.6 (sweep); 21.5, 20.9, 22.2 (rerun) | **compute** | 80% at 8k in the sweep; 89–95% in the rerun |

**Memory side: naive and sdpa_math.** Their intensity is ≈ D/2 at every T, because the T² terms in the byte count dominate. That puts them about 5× below the ridge, so their speed is limited by memory bandwidth.

**Compute side: the flash-type kernels.** Their intensity grows as T/2, so they sit 7–26× above the ridge and are limited by matmul throughput.

Both statements depend on the byte models. For flash-type kernels, real traffic is above `flash_bytes_ideal`, because K and V are re-read for every query block. Their true intensity is therefore lower than plotted, but it is still well above the ridge at these T.

See `docs/figures/roofline.png`.

## 8. Predictions vs results

**No predictions were recorded.** `docs/LOG.md` was empty at run time; the Project Lead chose to skip this step. For reference, the quantities PLAN §9 asked to predict are:

| | measured |
|---|---|
| First T where naive runs out of memory | 32768 measured, but 16384 without sysmem fallback (§4, §9) |
| Speed-up at T=4k | sdpa_efficient 5.9× / 16.1×, triton 1.9× (6.7× in the rerun) / 19.5×, non-causal / causal |
| Side of the ridge | naive and sdpa_math on the memory side; sdpa_efficient and triton on the compute side |

## 9. Sanity checks (PLAN §10)

| check | result | evidence |
|---|---|---|
| Compute ceiling: no tflops above matmul_tflops | **PASS** | The highest value is 21.93 TFLOP/s (triton, causal, T=8192), below 23.38. The highest rerun value is 22.15. |
| Bandwidth ceiling: naive_bytes/time ≤ 1.1 × bandwidth | **PASS** (marginal) | The highest is 160.8 GB/s at T=1024 non-causal, against a limit of 166.2. Results are 156.1 at T=512 and 99–116 at T ≥ 2048. At T ≤ 1024, S and P are 16 MiB or less, so cache effects are plausible. |
| Naive memory grows about 4× per doubling of T | **PASS** | `extra_mem_mb` grows 3.78, 3.88, 3.94, 3.97, 3.98, 3.99× per doubling |
| Naive's first OOM matches the estimate | **FAIL (cause found)** | The estimate for S and P at T=16384 is 2·(2·1·8·16384²) bytes = 8.0 GiB, more than the 5080 MiB free, so it should run out at 16384. Instead it ran, with peak 8264 / 8520 MiB, and bench noted "peak exceeds VRAM (sysmem fallback?)". It also ran 5.4× (non-causal) and 15.9× (causal) slower than the T=8192 time scaled by 4. **Cause:** the driver spilled the allocation into shared system memory. The "Prefer No Sysmem Fallback" policy did not take effect for this process. With fallback disabled, naive's first OOM would be at 16384, as estimated. sdpa_math, which needs more memory, did run out at 16384. |
| Flash-type memory grows about 2× and extra stays small | **PASS** | sdpa_efficient and triton `extra_mem_mb` grows exactly 2.00× per doubling, and is 16 MiB at 16k against 48 MiB of inputs. sdpa_flash is unavailable and could not be checked. |
| Causal speed: tiled kernels faster by up to about 2×, naive not | **PASS** (with the rerun for triton) | **sdpa_efficient:** non-causal/causal = 1.73, 1.91, 1.93, 1.95 at T = 4k to 32k. **triton:** 2.35, 2.09, 2.00 at T = 8k to 32k; in the rerun, 1.79 at 2k and 1.85 at 4k. The sweep's 4.8–6.4 at T=1k–4k comes from the slow non-causal rows. **naive:** causal is *slower* (ratio 0.46–0.63), because it computes the full S and then masks it. |
| Accuracy: error below 1e-2 for every ok row with an error value | **PASS** | The largest `max_abs_err_vs_ref` is 1.53e-3 (naive, causal, T=256). |
| Repeatability: reruns agree within about 5% | **FAIL (cause found)** | Rerun differences in ms, see the table below. **Cause:** GPU clock and power-state variation, from the Balanced plan and other apps. After the reruns, nvidia-smi showed 2520 MHz against a 3105 MHz maximum, with clock-event reason 0x400 active. The before/after bandwidth drift of 14.8% points the same way. |
| Not a bug: Triton slow at small T | noted | At T ≤ 512 every implementation takes 0.05–0.3 ms, dominated by launch overhead. Those rows vary ±15–90% between runs. |

**Repeatability reruns** (`results/rerun1`, `results/rerun2`):

| impl | causal | T | sweep ms | rerun ms | Δ |
|---|---|---|---|---|---|
| sdpa_math | True | 1024 / 2048 / 4096 | 2.444 / 10.12 / 40.01 | 2.456 / 10.16 / 40.16 | +0.5 / +0.4 / +0.4% |
| triton | True | 2048 / 4096 | 0.236 / 0.889 | 0.224 / 0.888 | −5.0 / −0.1% |
| sdpa_efficient | False | 1024 / 2048 / 4096 / 8192 | 0.134 / 0.465 / 1.865 / 7.603 | 0.158 / 0.548 / 2.189 / 8.086 | +17.6 / +18.0 / +17.4 / +6.4% |
| triton | False | 1024 / 2048 / 4096 / 8192 | 0.346 / 1.313 / 5.720 / 7.373 | 0.113 / 0.400 / 1.647 / 6.204 | −67 / −70 / −71 / −16% |

The memory-bound and causal configurations repeat within 0.5%. The non-causal compute-bound configurations do not.

## 10. Known limitations

- **The byte counts are models.** `naive_bytes` is a lower bound, since a real unfused pipeline makes extra passes for scaling and masking. `flash_bytes_ideal` is below real traffic, since K and V are re-read for every query block. Roofline positions follow from these models.
- **No L2 flush between reps.** At T ≤ 1024, naive's S and P are small enough to benefit from cache (§9, bandwidth check).
- **Laptop clocks vary.** This run used the Balanced plan with other GPU apps open, and clocks visibly changed during it (§2, §9). Each configuration ran **once** (median of 20 calls), and the reruns cover only 22 configurations.
- **Sysmem fallback was active**, so naive's T=16384 rows measure host-spill behaviour, not VRAM.
- **sdpa_flash is absent** from this torch build. "FlashAttention" here means the Triton FA-2 kernel and the sdpa_efficient tiled kernel.
- **Forward pass only**, fp16, B=1, H=8, D=64.
- **No predictions** were made before the run.

**For a cleaner rerun:**
1. Set the Windows power mode to Best performance, and close Steam and the browsers.
2. Check that the fallback policy applies to `.venv/Scripts/python.exe`. One way: run naive at T=16384 alone and confirm it gives `oom`.
3. Write the predictions first, then rerun the §9 sequence.

## 11. How to reproduce

From the repo root in Git Bash on Windows, using the shared venv:

```bash
PY=.venv/Scripts/python.exe
PYTHONPATH=src $PY -m experiments.bench --smoke --out-dir results/smoke
PYTHONPATH=src $PY -m experiments.roofline                                   # results/roofline.json
PYTHONPATH=src $PY -m experiments.bench                                      # results/bench.csv, env.json
PYTHONPATH=src $PY -m experiments.roofline --out results/roofline_after.json
PYTHONPATH=src $PY -m experiments.plots                                      # results/*.png
# §10 repeatability reruns
PYTHONPATH=src $PY -m experiments.bench --impls triton,sdpa_efficient --max-T 8192 --causal false --out-dir results/rerun1
PYTHONPATH=src $PY -m experiments.bench --impls triton,sdpa_math --max-T 4096 --causal true --out-dir results/rerun2
$PY -m pytest     # 64 tests
```

The code is at commit `f332860`. Figures: `docs/figures/time_vs_T.png`, `docs/figures/memory_vs_T.png`, `docs/figures/roofline.png`.
