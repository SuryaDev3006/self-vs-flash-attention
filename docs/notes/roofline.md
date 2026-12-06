# roofline worker notes

## What I built
- `src/experiments/roofline.py`: measures device bandwidth (fp16 `dst.copy_(src)`, bytes = 2 x size) and the fp16
  matmul peak (square `a @ b`, FLOPs = 2N^3, best of N in {4096, 8192}). Both are timed with `common.time_ms`
  (5 warm-up calls, median of 20 reps), and the result is written to `roofline.json` with exactly the SPEC §5 keys.
  `--quick` uses a 64 MiB copy, N=1024 only, 2 warm-up calls and 5 reps.
- `src/experiments/plots.py`: draws `time_vs_T.png`, `memory_vs_T.png` and `roofline.png` at 150 dpi with the Agg
  backend, from `bench.csv`, the roofline JSON and `env.json` (optional).
- `tests/test_plots.py`: writes a synthetic bench.csv (ok/oom/skipped/unavailable rows) and a synthetic roofline.json,
  with and without env.json, and checks that three non-empty PNGs come out. No GPU needed.
- `tests/test_roofline.py` (`cuda`): runs `--quick`, then checks the key set equals SPEC, the numbers are positive
  floats, ridge = tflops·1e3/gbs, and the method strings show the quick sizes. The output's parent dir does not
  exist beforehand, so the test also checks that it gets created.

## Decisions SPEC didn't cover
- The copy size is `min(cap, free/8)` with cap = 512 MiB, or 64 MiB under `--quick`, so the free/8 limit applies in quick mode too.
- Matmul inputs are `randn`, not zeros, because all-zero operands can overstate the peak.
- `bandwidth_method` / `matmul_method` record the sizes, warm-up and reps used; the matmul string also records the
  TFLOP/s for each N and which N was best.
- Colours come from the static `registry.SPECS` order (C0–C4), so plotting never depends on whether an implementation
  imports. A key not in the registry is drawn grey.
- time/memory figures: only `ok` rows are drawn as lines. `oom` (✕) and `unavailable` (hollow ○) are drawn in the
  implementation's colour at a fixed height near the bottom edge (x in data coordinates, y in axes coordinates).
  `skipped` and `error` rows are not drawn. memory_vs_T gets the same markers ("same layout").
- The legend for the time/memory figures sits outside the panels on the right, so it never covers data or the VRAM line.
- roofline.png: each point gets a `T=<N>` label. B, H and D come from each CSV row. The legend lists only
  implementations that have a point. With no qualifying rows the figure still draws the roofs and the ridge.
  The x range is [min(AI, ridge)/8, max(AI, ridge)·8].
- `causal` is parsed with `== "True"` rather than relying on pandas' bool inference.

## Deviations
None.

## Known limits
- Bandwidth comes from one copy kernel. Attention kernels may reach a different effective bandwidth.
- The matmul peak is cuBLAS fp16 with whatever accumulation it picks (fp32 for these sizes in practice), not a
  theoretical tensor-core peak. On a laptop GPU the clock depends on power and thermal state, so repeated runs can
  vary by a few percent.
- `--quick` numbers (64 MiB, N=1024) understate both peaks. They exist only for tests.
- On roofline.png, flash-style points use `flash_bytes_ideal`, so their x is an upper bound on true intensity
  (the figure says so). Naive and sdpa_math points use `naive_bytes`, which is a lower bound on their traffic.

## Commands (from the worktree root, Git Bash)
    C:/Python/Experiments/.venv/Scripts/python.exe -m pytest tests/test_roofline.py tests/test_plots.py -q
    # smoke (< 30 s; measured ~13 s):
    PYTHONPATH=src C:/Python/Experiments/.venv/Scripts/python.exe -m experiments.roofline --quick --out "$(mktemp -d)/roofline.json" && C:/Python/Experiments/.venv/Scripts/python.exe -m pytest tests/test_plots.py -q
    # Lead only (full measurement, then figures):
    PYTHONPATH=src C:/Python/Experiments/.venv/Scripts/python.exe -m experiments.roofline
    PYTHONPATH=src C:/Python/Experiments/.venv/Scripts/python.exe -m experiments.plots --results-dir results --roofline results/roofline.json
