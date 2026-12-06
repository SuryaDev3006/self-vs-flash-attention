# Task: bench worker

## Goal
The naive and SDPA attention implementations, plus the sweep that writes `bench.csv` and `env.json` (SPEC §§1, 4–6).

## Files you own
`src/experiments/attn_naive.py`, `src/experiments/attn_sdpa.py`, `src/experiments/bench.py`,
`tests/test_attn_naive.py`, `tests/test_attn_sdpa.py`, `tests/test_bench.py`, `docs/notes/bench.md`.

## Files you may read
`CLAUDE.md`, `docs/SPEC.md`, `src/experiments/common.py`, `src/experiments/registry.py`, `tests/conftest.py`, `pyproject.toml`.

## Build
- **`attn_naive.attention`:**
  - S = (q @ k.transpose(-2, -1)) * sm_scale; if causal, `masked_fill` positions j > i with -inf;
  - P = softmax(S, dim=-1); O = P @ v;
  - plain fp16 ops; the T×T matrices are materialised on purpose.
- **`attn_sdpa`:**
  - `attention_flash`, `attention_efficient` and `attention_math` each run
    `F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=sm_scale)` inside
    `torch.nn.attention.sdpa_kernel(SDPBackend.X)` with exactly one backend
    (FLASH_ATTENTION, EFFICIENT_ATTENTION, MATH respectively);
  - a `RuntimeError` whose message contains "No available kernel" becomes `ImplUnavailable`;
  - the reason is in warnings, not in the exception: record them with `warnings.catch_warnings(record=True)` and
    `warnings.simplefilter("always")`, and put the relevant lines (e.g. "Torch was not compiled with flash attention") into the reason;
  - any other RuntimeError propagates.
- **`bench.py`:** SPEC §§4–6 exactly: the per-config procedure, failure handling, CSV format with row-by-row flush,
  the env.json keys including the `sdpa_unavailable` probe, the VRAM-exceeded note, and `main(argv)`.
- Look up `registry.IMPLS` and `registry.IMPORT_ERRORS` as module attributes at call time.

## Required tests
- **Implementations** (all marked `cuda`):
  - naive, sdpa_math and sdpa_efficient match `reference_attention` (atol 1e-2) at T ∈ {64, 128, 1000},
    causal and non-causal, B=1, H=2, D=64;
  - with causal=True, output row 0 equals `v[..., 0, :]` (atol 1e-3);
  - sdpa_flash either matches the reference or raises `ImplUnavailable` (accept both).
- **Smoke file test:** `bench.main(["--smoke", "--out-dir", str(results_dir)])` writes a CSV whose header equals the SPEC
  list exactly and whose statuses are all in {ok, unavailable}, plus an `env.json` with exactly the SPEC keys.
- **Failure paths:** use `monkeypatch.setitem` / `monkeypatch.setattr` on `registry.IMPLS` and `registry.IMPORT_ERRORS`
  to install fake implementations that return `torch.zeros_like(q)` except where they raise. Never cause a real OOM.
  - OOM: a fake raising `torch.cuda.OutOfMemoryError` at T == 512 gives `oom` at 512 and `skipped` for every larger T in the run;
  - unavailable: a fake raising `ImplUnavailable("x")` gives `unavailable` with note "x"; a key only in IMPORT_ERRORS
    gives `unavailable` rows with its reason;
  - error: a fake raising `ValueError` gives `error`, and later rows and implementations still run;
  - every row's numeric fields follow the empty-unless-ok rule.

## Smoke command (< 30 s)
`PYTHONPATH=src C:/Python/Experiments/.venv/Scripts/python.exe -m experiments.bench --smoke --out-dir "$(mktemp -d)"`
Every status must be ok or unavailable.

## Must not
- run the full sweep;
- write to `results/`;
- run the CLI as a subprocess in tests (`python -m experiments.bench`);
- touch files you don't own;
- silently fall back to another SDPA backend.

## Definition of done
The CLAUDE.md "Done", plus the reason for each `unavailable` case recorded in `docs/notes/bench.md`.
