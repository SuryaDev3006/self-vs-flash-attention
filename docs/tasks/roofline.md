# Task: roofline worker

## Goal
Measure the GPU's memory bandwidth and fp16 matmul peak, and draw the three figures (SPEC §§5–6).

## Files you own
`src/experiments/roofline.py`, `src/experiments/plots.py`, `tests/test_roofline.py`, `tests/test_plots.py`, `docs/notes/roofline.md`.

## Files you may read
`CLAUDE.md`, `docs/SPEC.md`, `src/experiments/common.py`, `src/experiments/registry.py`, `tests/conftest.py`, `pyproject.toml`.

## Build
### `roofline.py`
- **Bandwidth:** device-to-device copy of one fp16 tensor into another (`dst.copy_(src)`). Source size =
  min(512 MiB, free/8) bytes, rounded down to an even number. Bytes = 2 × size (read + write).
  Median of 20 reps after 5 warm-up calls, via `common.time_ms`.
- **Compute peak:** square fp16 matmuls at N ∈ {4096, 8192}; FLOPs = 2N³; median of 20 reps after 5 warm-up calls.
  Report the best of the two.
- **`--quick`:** 64 MiB copy, N = 1024 only, warmup=2, reps=5.
- The `*_method` strings state the sizes, warm-up and reps actually used.
- Write exactly the SPEC roofline.json keys; `main(argv)` per SPEC §6.

### `plots.py`
- **Colours:** one fixed colour per implementation from the registry table order (tab10 C0–C4), the same in all three figures.
- **Labels:** every axis labelled with units (ms, MiB, FLOP/byte, TFLOP/s).
- **`time_vs_T.png`:** log-log; two panels, non-causal and causal. `oom` and `unavailable` drawn as distinct markers
  along the bottom edge of the panel at their T; the legend explains them.
- **`memory_vs_T.png`:** `peak_mem_mb` vs T, same layout; dashed line at `gpu_total_mem_mb` when `env.json` is present.
- **`roofline.png`:** log-log.
  - Bandwidth diagonal TFLOP/s = bandwidth_gbs·AI/1e3; roof at matmul_tflops; ridge point marked.
  - Points: every `ok` non-causal row at T ∈ {2048, 4096, 8192}; x = attention_flops/bytes, y = tflops.
  - Bytes: `naive_bytes` for naive and sdpa_math, `flash_bytes_ideal` for the rest.
  - An on-plot note: flash's real traffic is above the ideal count.
- Use the formulas from `common`; don't re-derive them.

## Required tests
- `plots.main([...])` on a small synthetic `bench.csv` written by the test (ok, oom, skipped and unavailable rows for several
  implementations), plus a synthetic `roofline.json` and `env.json` in `results_dir`, produces three non-empty PNGs. No GPU needed.
- `roofline.main(["--quick", "--out", str(results_dir / "r.json")])` writes JSON whose key set equals the SPEC list,
  with positive numbers and ridge = tflops·1e3/gbs. Marked `cuda`.

## Smoke command (< 30 s)
`PYTHONPATH=src C:/Python/Experiments/.venv/Scripts/python.exe -m experiments.roofline --quick --out "$(mktemp -d)/roofline.json" && C:/Python/Experiments/.venv/Scripts/python.exe -m pytest tests/test_plots.py -q`

## Must not
- run roofline without `--quick`;
- write to `results/`;
- import `bench` (not yours, and it may not exist yet);
- touch files you don't own.

## Definition of done
The CLAUDE.md "Done".
