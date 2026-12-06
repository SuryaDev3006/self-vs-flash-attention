# bench worker notes

## What I built
- `src/experiments/attn_naive.py`: fp16 `S = q@kᵀ·scale` → causal `masked_fill(-inf)` (j > i) → softmax → `@ v`. Materialises T×T on purpose.
- `src/experiments/attn_sdpa.py`: `attention_flash|efficient|math`, each `F.scaled_dot_product_attention(..., is_causal, scale)`
  inside `sdpa_kernel(<one backend>)`. "No available kernel" RuntimeError → `ImplUnavailable(reason)`; other RuntimeErrors propagate. No fallback.
- `src/experiments/bench.py`: SPEC §§4–6 sweep, `bench.csv` (row-by-row flush), `env.json`, `main(argv)`.
- Tests: `tests/test_attn_naive.py`, `tests/test_attn_sdpa.py`, `tests/test_bench.py`.

## Decisions SPEC didn't cover
- **Impl order with keys outside `registry.SPECS`** (test fakes): SPECS table order first, then remaining `IMPLS` keys, then
  remaining `IMPORT_ERRORS` keys, in insertion order (`bench.known_keys`). `--impls` filters but never reorders.
- **Key in both IMPLS and IMPORT_ERRORS:** IMPLS wins (the function exists, so it is run). Can't happen with the real registry.
- **`sdpa_unavailable` probe, exception other than ImplUnavailable:** swallowed so env.json is still written; the sweep then
  records it as an `error` row. Probe uses sm_scale = 1/sqrt(64).
- **ImplUnavailable reason:** recorded warnings, cut at " (Triggered internally", minus the noise lines about backends we
  disabled on purpose ("... not used because:", "... has been runtime disabled."), de-duplicated, joined with "; ".
  Falls back to the RuntimeError text if nothing is left.
- **driver_version:** empty nvidia-smi output is treated as a failure → null.
- `tflops` is computed inside the guarded measurement, so a (theoretical) 0 ms median becomes an `error` row, not a crash.
- Step 6 (drop references): q/k/v/out live only in `_measure`'s frame; they die when it returns or when the except clause
  ends (Python deletes `e`), then `torch.cuda.empty_cache()` runs for every attempted config.

## Deviations
- None from SPEC. Built against SPEC as of main `952789e` (subprocess rule clarified, nvidia-smi `timeout=5`);
  this branch is based on `004acf8`, which still has the older wording.

## `unavailable` cases and why
| key | reason (as recorded) | cause |
|---|---|---|
| sdpa_flash | `Torch was not compiled with flash attention.` | The Windows torch 2.10.0+cu128 wheel ships without the FlashAttention kernel. Expected per SPEC §1. |
| triton | `ModuleNotFoundError: No module named 'experiments.attn_triton'` | Only on this branch: the triton worker's module isn't merged yet. Goes away after merge. |

## Known limits
- `max_abs_err_vs_ref` at T=4096 needs ~1.5 GB for the float32 reference (S, mask, softmax at H=8); an OOM there is
  reported as `oom` for the impl, as SPEC §4 step 5 says ("anywhere in steps 1–4").
- The sweep requires CUDA; there is no CPU path.

## Commands
```
C:/Python/Experiments/.venv/Scripts/python.exe -m pytest
PYTHONPATH=src C:/Python/Experiments/.venv/Scripts/python.exe -m experiments.bench --smoke --out-dir "$(mktemp -d)"
```
Last run: 44 passed in 1.2 s; smoke in 2.8 s, all statuses ok/unavailable.

## What the bench tests pin down
- `max_abs_err_vs_ref`: a zeros fake must report exactly max|reference_attention| (rel 1e-3), so 0.0 or out-vs-out fails.
- `tflops`: every ok row in every test is checked against `attention_flops(...)/(ms·1e-3)/1e12` (rel 1e-6), causal halving included.
- VRAM note: `mem_get_info` patched to a 1 MiB total → every ok row carries `peak exceeds VRAM (sysmem fallback?)`.
  Uses real `naive` (peak ~11 MiB): a zeros fake peaks at exactly 1 MiB at T=256, which is not "> total".
  Unpatched smoke runs must have an empty note on every ok row.
- Each of these was mutation-checked: breaking the corresponding line in bench.py makes the test fail.
