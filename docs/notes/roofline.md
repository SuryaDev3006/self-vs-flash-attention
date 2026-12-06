# roofline worker notes

## What I built
- `src/experiments/roofline.py`: measures device bandwidth (fp16 `dst.copy_(src)`, bytes = 2 x size) and the fp16
  matmul peak (square `a @ b`, FLOPs = 2N^3, best of N in {4096, 8192}). Both are timed with `common.time_ms`
  (5 warm-up calls, median of 20 reps), and the result is written to `roofline.json` with exactly the SPEC §5 keys.
  `--quick` uses a 64 MiB copy, N=1024 only, 2 warm-up calls and 5 reps.
- `src/experiments/plots.py`: draws `time_vs_T.png`, `memory_vs_T.png` and `roofline.png` at 150 dpi with the Agg
  backend, from `bench.csv`, the roofline JSON and `env.json` (optional). The roofline point maths is the pure
  function `roofline_points(df)`, which returns `(impl, T, intensity, tflops)` for each point.
- `tests/test_plots.py`:
  - writes a synthetic bench.csv (ok/oom/skipped/unavailable/error rows) with and without env.json, then checks the
    three PNGs and that their pixel size equals figsize x 150 dpi (read from the PNG IHDR chunk);
  - `roofline_points` is checked against `common.attention_flops` (non-causal) / `naive_bytes` (naive, sdpa_math)
    or `flash_bytes_ideal` (triton, sdpa_efficient). It uses non-sweep B/H/D, and a causal row, a T outside the set
    and an oom row must all be excluded.
- `tests/test_roofline.py`:
  - `cuda`: `--quick` on the GPU gives the SPEC key set, positive floats, ridge = tflops·1e3/gbs, and the quick
    sizes in the method strings. The output's parent dir is created by `main`.
  - no GPU: with `time_ms` patched to 1.0 ms and `mem_get_info` patched, asserts gbs = 2·size/1e-3/1e9 (size
    computed in the test from the min(cap, free/8)-rounded-even rule, for both the free/8 branch and the 64 MiB cap)
    and tflops = 2N³/1e-3/1e12. A separate test checks that the larger N is reported as best.
- Mutation-checked: breaking the byte-class choice, the causal filter, the dpi, D, the factor 2 in bandwidth, the
  even rounding, 2N³ or best-of each makes a test fail. Hard-coding B or H is not caught, but B and H cancel out of
  intensity, so that change would not alter any result.

## Decisions SPEC didn't cover
- The copy size is `min(cap, free/8)` with cap = 512 MiB, or 64 MiB under `--quick`, so the free/8 limit applies in quick mode too.
- Matmul inputs are `randn`, not zeros, because all-zero operands can overstate the peak.
- `roofline.DEVICE` (default `"cuda"`) is a test hook only. The GPU-free test sets it to `"cpu"` so tensors can be
  allocated while `time_ms` is patched. Nothing else changes it.
- `bandwidth_method` / `matmul_method` record the sizes, warm-up and reps used; the matmul string also records the
  TFLOP/s for each N and which N was best.
- Colours come from the static `registry.SPECS` order (C0–C4), so plotting never depends on whether an implementation
  imports. A key not in the registry is drawn grey.
- time/memory figures: only `ok` rows are drawn as lines. `oom` (✕) and `unavailable` (hollow ○) are drawn in the
  implementation's colour near the bottom edge (x in data coordinates, y in axes coordinates). Each implementation
  gets its own height (0.03 + 0.03·index in axes units), so markers at the same T don't hide each other. `skipped`
  and `error` rows are not drawn. memory_vs_T gets the same markers ("same layout").
- Matplotlib's autoscale ignores those markers (because of their mixed transform), so both panels' T range is set
  explicitly to span every row's T in bench.csv, with a quarter-octave margin. Markers can't fall outside the panel,
  and both panels share one T range. `test_status_markers_inside_panel_T_range` covers this.
- The legend for the time/memory figures sits outside the panels on the right, so it never covers data or the VRAM line.
- roofline.png:
  - There is one `T=<N>` label per x position, at its highest point. Implementations that share a byte formula
    share x, so their labels would otherwise overlap.
  - B, H and D come from each CSV row.
  - The legend lists only implementations that have a point, and is left out when there are none. With no points
    the figure still draws the roofs and the ridge.
  - The x range is [min(AI, ridge)/8, max(AI, ridge)·8].
  - The on-plot note says x = FLOPs / bytes, where bytes is a lower bound on traffic, so each x is an upper bound on
    intensity. It also says which byte formula each implementation uses and that real flash traffic is above the
    ideal count.
  - The traffic note sits under the data (zorder 1), and the ridge marker and points are drawn at zorder 5, so the
    note can't hide them.
- `causal` is parsed with `== "True"` rather than relying on pandas' bool inference.

## Deviations
None.

## Known limits
- Bandwidth comes from one copy kernel. Attention kernels may reach a different effective bandwidth.
- The matmul peak is what cuBLAS fp16 `a @ b` achieves with PyTorch's default settings, not a theoretical
  tensor-core peak. I did not check the accumulation precision; PyTorch allows reduced-precision fp16 reductions by
  default. On a laptop GPU the clock depends on power and thermal state, so repeated runs can vary by a few percent.
- `--quick` numbers (64 MiB, N=1024) understate both peaks. They exist only for tests.
- On roofline.png, flash-style points use `flash_bytes_ideal`, so their x is an upper bound on true intensity (the
  figure says so). Naive and sdpa_math points use `naive_bytes`, which is a lower bound on their traffic, so their x
  is also an upper bound.

## Commands (from the worktree root, Git Bash)
    C:/Python/Experiments/.venv/Scripts/python.exe -m pytest tests/test_roofline.py tests/test_plots.py -q
    # smoke (< 30 s; measured ~8 s):
    PYTHONPATH=src C:/Python/Experiments/.venv/Scripts/python.exe -m experiments.roofline --quick --out "$(mktemp -d)/roofline.json" && C:/Python/Experiments/.venv/Scripts/python.exe -m pytest tests/test_plots.py -q
    # Lead only (full measurement, then figures):
    PYTHONPATH=src C:/Python/Experiments/.venv/Scripts/python.exe -m experiments.roofline
    PYTHONPATH=src C:/Python/Experiments/.venv/Scripts/python.exe -m experiments.plots --results-dir results --roofline results/roofline.json
