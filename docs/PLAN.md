# PLAN: FlashAttention vs naive attention on a measured roofline

**How to use this file.** It is read by a human Project Lead, one Architect session, three Worker sessions and a reviewer subagent.
- Sections 1–2 describe this project and this machine. To reuse the plan on other hardware, edit only those two sections.
- Every later section refers to the values in section 2 by placeholder: `<python>`, `<run>` and `<pkg>`.
- **The Architect starts at section 12.** Workers don't need this file: they work from `CLAUDE.md`, `docs/SPEC.md` and their own brief.

---

## 1. Project goal

Determine how much faster and more memory-efficient FlashAttention is compared to standard naive attention on a 6 GB laptop GPU, and map where each implementation sits on the GPU's measured roofline. Compare five forward-pass attention implementations across varying sequence lengths—recording execution time, achieved TFLOP/s, peak memory, and numerical accuracy—alongside empirical measurements of the GPU's real memory bandwidth and FP16 matmul compute peak.

## 2. Target environment and constraints

| | |
|---|---|
| OS / shell | Windows (native, not WSL), Git Bash |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM) |
| Stack | PyTorch 2.10.0+cu128, `triton-windows` 3.6, `numpy`, `pandas`, `matplotlib`, `pytest` (pinned in `requirements.txt`) |
| `<python>` | `C:/Python/Experiments/.venv/Scripts/python.exe`, one shared venv for every session and worktree |
| `<pkg>` | `experiments`: the package in `src/experiments/`, imported as `experiments.*` |
| `<run>` | `PYTHONPATH=src <python>`. Every module is run as `<run> -m <pkg>.<module>` from the repo or worktree root. `PYTHONPATH=src` is relative, so each worktree runs its own code |
| Install policy | The project itself is **not** installed into the venv (no editable install). Code is found only through `PYTHONPATH=src` (CLI) and `pythonpath = ["src"]` (pytest) |

---

## 3. Roles and file ownership

**Roles**
- **Project Lead (human).**
  - Approves every plan and answers questions.
  - Decides every contract change.
  - Runs the full GPU measurements.
  - Owns the conclusions.
- **Architect (main checkout).**
  - Writes the contract and the shared foundation.
  - Reviews each worker branch with the reviewer subagent and merges it.
  - On request, writes `docs/RESULTS.md` from the results files.
  - **Never writes worker-owned files, not even stubs.**
- **Workers (one git worktree each).** Each builds one work package (section 5) against `docs/SPEC.md` and touches only its own files.
- **spec-reviewer (subagent, read-only).** Reviews each branch before it is merged.

**Why the three workers can start at the same time:**
- Each depends only on the foundation, never on another worker's code.
- The registry tolerates missing modules.
- The plots are tested on synthetic data.

**Ownership**

| Owner | Files |
|---|---|
| Project Lead | `docs/PLAN.md`, `docs/LOG.md`, `docs/figures/`, `README.md`, `requirements.txt`, `uv.lock`, `.python-version`, `.gitignore`, `.claude/settings.json` |
| Architect | `CLAUDE.md`, `docs/SPEC.md`, `docs/tasks/*.md`, `docs/RESULTS.md`, `.claude/agents/spec-reviewer.md`, `pyproject.toml` (the `[tool.pytest.ini_options]` table only), `src/<pkg>/__init__.py`, `src/<pkg>/common.py`, `src/<pkg>/registry.py`, `tests/conftest.py`, `tests/test_common.py`, `tests/test_registry.py` |
| triton worker | `src/<pkg>/attn_triton.py`, `tests/test_attn_triton.py`, `docs/notes/triton.md` |
| bench worker | `src/<pkg>/attn_naive.py`, `src/<pkg>/attn_sdpa.py`, `src/<pkg>/bench.py`, `tests/test_attn_naive.py`, `tests/test_attn_sdpa.py`, `tests/test_bench.py`, `docs/notes/bench.md` |
| roofline worker | `src/<pkg>/roofline.py`, `src/<pkg>/plots.py`, `tests/test_roofline.py`, `tests/test_plots.py`, `docs/notes/roofline.md` |
| nobody (gitignored) | `results/`: written only by the Lead's runs, and by tests into temp directories |

A file not in this table belongs to the Project Lead. Anyone who needs one created or changed asks first.

---

## 4. The contract (becomes `docs/SPEC.md`)

### 4.1 Attention interface
```python
def attention(q, k, v, causal: bool, sm_scale: float) -> torch.Tensor
```
- **Inputs:** `q`, `k` and `v` have shape `(B, H, T, D)`, dtype `float16`, are contiguous and on CUDA, and don't require grad.
- **Output:** same shape and dtype as `q`.
- **Causal masking:** with `causal=True`, query `i` attends to keys `0..i`, so the diagonal is included.
- **When it can't run:** if an implementation can't run on this build, GPU or shape, it raises `ImplUnavailable(reason)`. **It never falls back silently to another code path.**

| Key | Module : function | What it is |
|---|---|---|
| `naive` | `<pkg>.attn_naive : attention` | Explicit fp16 $T \times T$ materialisation |
| `sdpa_flash` | `<pkg>.attn_sdpa : attention_flash` | SDPA forced to `SDPBackend.FLASH_ATTENTION` |
| `sdpa_efficient` | `<pkg>.attn_sdpa : attention_efficient` | SDPA forced to `SDPBackend.EFFICIENT_ATTENTION` |
| `sdpa_math` | `<pkg>.attn_sdpa : attention_math` | SDPA forced to `SDPBackend.MATH` |
| `triton` | `<pkg>.attn_triton : attention` | Forward-only FlashAttention-2 kernel (section 5.1) |

### 4.2 `src/<pkg>/registry.py`
- `IMPLS: dict[str, Callable]` holds every key whose module imported successfully, in the table order above.
- `IMPORT_ERRORS: dict[str, str]` maps each key that failed to import to a one-line reason.
- Each module is imported with `importlib` inside `try/except Exception`, so one broken module never hides the others.
- Before the workers merge, every key is in `IMPORT_ERRORS`. That is expected, and the tests must allow it.

### 4.3 `src/<pkg>/common.py`
- **`class ImplUnavailable(Exception)`.**
- **`make_qkv(B, H, T, D, seed, device="cuda", dtype=torch.float16) -> (q, k, v)`:**
  - deterministic for a given seed (use a `torch.Generator` on the device);
  - standard normal values;
  - contiguous.
- **`reference_attention(q, k, v, causal, sm_scale) -> Tensor`:**
  - plain PyTorch in float32;
  - the single ground truth for every correctness check;
  - returns float32.
- **`attention_flops(B, H, T, D, causal)`** = $4BHT^2D$, halved when `causal=True`.
- **`naive_bytes(B, H, T, D)`** = $2 \cdot (4BHTD + 4BHT^2)$.
  - This counts reading Q, K and V, writing S, reading S, writing P, reading P and writing O, at 2 bytes per fp16 value.
  - It is a lower bound: a real unfused pipeline adds passes for scaling and masking.
- **`flash_bytes_ideal(B, H, T, D)`** = $2 \cdot 4BHTD$.
  - This counts reading Q, K and V once and writing O once.
  - Real traffic is higher, because K and V are re-read for every query block.
- **Bytes** are the same for causal and non-causal.
- **Arithmetic intensity** = FLOPs / bytes, with no other factor.
- **`time_ms(fn, warmup=5, reps=20) -> float`.** The median of `reps` calls, timed with CUDA events.
  - Synchronize before starting.
  - Make `warmup` untimed calls first. These absorb Triton's JIT compile time.
  - Synchronize before reading the events.
  - The timed region contains only `fn()`: no input allocation, no reference computation.

### 4.4 Sweep
- B = 1, H = 8, D = 64, `sm_scale` = $1/\sqrt{D}$.
- T ∈ {256, 512, 1024, 2048, 4096, 8192, 16384, 32768}.
- causal ∈ {False, True}.
- **Loop order:** implementation, then causal, then T increasing.
- The sweep needs no tuning per GPU. Out-of-memory handling stops each implementation at whatever T this GPU can't fit.

**For each (impl, causal, T):**
1. `q, k, v = make_qkv(..., seed=0)`. Record `base = torch.cuda.memory_allocated()`.
2. `ms = time_ms(lambda: impl(q, k, v, causal, sm_scale))`.
3. Measure memory:
   - call `torch.cuda.reset_peak_memory_stats()`;
   - call the implementation once and synchronize;
   - `peak = torch.cuda.max_memory_allocated()`;
   - `peak_mem_mb = peak / 2²⁰`;
   - `extra_mem_mb = (peak − base) / 2²⁰`, which is the memory the attention itself needs on top of its inputs.
4. **Error check, for T ≤ 4096 only:** `max_abs_err_vs_ref` = max |out.float() − reference_attention(...)|. Leave it empty above 4096, because the fp32 reference itself needs T² memory.
5. **Failures** (the sweep always continues):
   - `torch.cuda.OutOfMemoryError` → `oom`. Then `torch.cuda.empty_cache()`, and every larger T for this impl and causal setting is recorded as `skipped`.
   - `ImplUnavailable`, or a key in `IMPORT_ERRORS` → `unavailable`, with the reason in `note`.
   - Any other exception → `error`, with the first 200 characters of the message in `note`.
6. Delete the tensors and call `torch.cuda.empty_cache()` before the next configuration.

### 4.5 Output files (all under `results/`, gitignored)

**`bench.csv`** has one row per configuration, is written and flushed row by row (so a crash keeps the partial results), and has exactly these columns:
`impl, causal, B, H, T, D, ms, tflops, peak_mem_mb, extra_mem_mb, max_abs_err_vs_ref, status, note`
- `status` ∈ {`ok`, `oom`, `skipped`, `unavailable`, `error`}.
- `tflops` = `attention_flops / (ms·10⁻³) / 10¹²`.
- Numeric fields are empty unless `status == "ok"`.

**`env.json`** is written at sweep start. It holds:
- GPU name, total memory, and free memory at start (`torch.cuda.mem_get_info()`);
- torch version and `torch.version.cuda`;
- Triton version, or `null`;
- Python version and OS;
- the driver version from `nvidia-smi`, if available;
- `IMPORT_ERRORS`;
- the SDPA backends found unavailable, each with its reason;
- the sweep parameters;
- an ISO timestamp.

**`roofline.json`** holds:
- `bandwidth_gbs` and `bandwidth_method`;
- `matmul_tflops` and `matmul_method`;
- `ridge_flop_per_byte`, which is `matmul_tflops·10³ / bandwidth_gbs`;
- GPU name and timestamp.

### 4.6 Command-line interface
Run every command from the repo or worktree root.
- **`<run> -m <pkg>.bench [--smoke] [--out-dir results] [--impls a,b] [--max-T N] [--causal both|true|false]`**
  - `--smoke`: T ≤ 512, `warmup=2`, `reps=5`.
- **`<run> -m <pkg>.roofline [--quick] [--out results/roofline.json]`**
  - `--quick`: small sizes, for tests only.
- **`<run> -m <pkg>.plots [--results-dir results] [--roofline results/roofline.json]`**

### 4.7 Test infrastructure (architect)
**`pyproject.toml`**, in `[tool.pytest.ini_options]`:
- `pythonpath = ["src"]`
- `testpaths = ["tests"]`
- `markers = ["cuda: needs a CUDA GPU"]`

**`tests/conftest.py`** provides:
- a `cuda` marker that skips cleanly when CUDA isn't available;
- a fixture that returns a fresh temp results directory.

No worker writes its own conftest.

---

## 5. Work packages (become `docs/tasks/<worker>.md`)

Every brief states: the goal, the files the worker owns, the files it may read, what to build, the required tests, a smoke command under 30 s, what it must not do, and its definition of done.

### 5.1 triton: `attn_triton.py`
**Build:** a forward-only FlashAttention-2 kernel, adapted from Triton's official fused-attention tutorial (06-fused-attention). Keep it simple:
- **Shapes and precision:**
  - head dim 64 only (any other D raises `ImplUnavailable`);
  - fp16 inputs with fp32 accumulation;
  - `BLOCK_M = BLOCK_N = 64`;
  - grid = (cdiv(T, BLOCK_M), B·H).
- **Any T:** mask the last block when T isn't a multiple of 64.
- **Causal:** iterate only over KV blocks at or below the diagonal (that skipping is where the causal speed-up comes from), and apply the element mask only on the diagonal block.
- **Leave out:** backward pass, FP8, TMA or tensor descriptors, warp specialisation and autotuning.
- **Shared memory:** start with `num_warps=4`, `num_stages=2`. Laptop GPUs have less shared memory than the GPUs the tutorial was tuned on. If Triton reports "out of resources", reduce `num_stages` first, and record that in the notes.
- **Comment the online-softmax update line by line:**
  - the running max `m`;
  - the running sum `l`;
  - rescaling the accumulator and `l` by `exp(m_old − m_new)` when the max grows;
  - the final division by `l`;
  - if the exp2 form is used, why `sm_scale` is multiplied by log₂e.

**Tests** (marked `cuda`):
- Match `reference_attention` with atol 1e-2 at T ∈ {64, 128, 1000}, causal and non-causal, B = 1, H = 2. T = 1000 checks the boundary masking.
- With `causal=True`, output row 0 equals `v[..., 0, :]`. This checks that the diagonal is included.
- A non-64 head dim raises `ImplUnavailable`.

**Notes (`docs/notes/triton.md`):** what came from the tutorial and what changed, the final `num_warps` and `num_stages`, and anything surprising.

### 5.2 bench: `attn_naive.py`, `attn_sdpa.py`, `bench.py`
**`attn_naive.py`:**
- S = (Q·Kᵀ)·sm_scale.
- If causal, set positions above the diagonal to −inf.
- P = softmax(S, dim=−1), then O = P·V.
- Plain fp16 PyTorch ops. The T × T matrices are materialised on purpose.

**`attn_sdpa.py`:**
- Three functions. Each wraps `F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=sm_scale)` in `torch.nn.attention.sdpa_kernel(SDPBackend.X)` with exactly one backend.
- A `RuntimeError` saying no kernel is available is turned into `ImplUnavailable` with the reason.

**`bench.py`:** the sweep and outputs in sections 4.4–4.6.

**Tests:**
- naive and sdpa_math match the reference at small T; the causal row-0 check.
- `--smoke` into a temp dir writes a CSV with exactly the contract columns, plus a valid `env.json`.
- **OOM path:** a fake implementation that raises `torch.cuda.OutOfMemoryError` at one T gives `oom` there and `skipped` above it.
- **Unavailable path:** an implementation raising `ImplUnavailable`, or a key in `IMPORT_ERRORS`, gives `unavailable` with a note.
- **Error path:** a generic exception gives `error`, and the sweep continues.

The OOM, unavailable and error tests use fake implementations, put in place by monkeypatching the registry. They must never trigger a real out-of-memory error.

### 5.3 roofline: `roofline.py`, `plots.py`
**`roofline.py`:**
- **Bandwidth:** a device-to-device copy of an fp16 tensor of min(512 MB, free memory / 8). Bytes = 2 × the tensor size (read plus write). Report the median of 20 repetitions after warm-up.
- **Compute peak:** square fp16 matmuls at N ∈ {4096, 8192}. FLOPs = 2N³. Report the best median.
- Use CUDA events and warm-up throughout.
- Write `roofline.json` (section 4.5). `bandwidth_method` and `matmul_method` must describe the sizes and repetitions used.

**`plots.py`:** reads `bench.csv` and `roofline.json` and writes three PNGs at 150 dpi:
- **The same colour for each implementation in all three plots**, with axis labels and units.
- `time_vs_T.png`: log-log time vs T, with causal and non-causal as two panels; `oom` and `unavailable` marked at the T where they happened.
- `memory_vs_T.png`: `peak_mem_mb` vs T, same layout, with a dashed line for the GPU's total memory from `env.json` when it is present.
- `roofline.png`: log-log, with:
  - the bandwidth diagonal and the compute roof, and the ridge point marked;
  - every `ok` implementation at T = 2048, 4096 and 8192 (non-causal), at x = arithmetic intensity and y = achieved TFLOP/s;
  - `naive_bytes` used for `naive` and `sdpa_math`, and `flash_bytes_ideal` used for the rest;
  - an on-plot note that flash's real traffic is above the ideal count.

**Tests:**
- `plots.py` on a small synthetic CSV and `roofline.json` in a temp dir produces three non-empty PNGs. Include `oom` and `unavailable` rows.
- `roofline.py --quick` writes JSON with exactly the contract keys (marked `cuda`).

---

## 6. Session rules (become `CLAUDE.md`, under 60 lines)

- **Python:**
  - Use `<python>` for everything and `<run>` for modules, from your repo or worktree root.
  - **Never** run `pip install`, `uv run`, `uv sync`, `uv add` or `uv lock`, and never create a venv. `uv run` or `uv sync` inside a worktree builds a fresh environment that can pull a CPU-only torch.
  - If you need a package, stop and ask.
- **Stay in your worktree:**
  - Use relative paths only.
  - Never edit a file outside your current working tree. That includes the main checkout reached by an absolute path.
- **Ownership:** edit only the files you own (section 3 table). A file you don't own is read-only to you.
- **Contract:**
  - `docs/SPEC.md`, `common.py`, `registry.py`, `conftest.py` and `pyproject.toml` change only through the Architect.
  - **If the contract looks wrong or incomplete, stop and say what and why. Don't work around it.**
- **GPU:**
  - Workers run tests and smoke commands only, each under 30 s.
  - **No session runs the full sweep or the roofline measurement. The Project Lead runs those.**
- **Tests:**
  - Tests write only to temp directories.
  - Tests that need CUDA use the `cuda` marker.
  - A test must fail if the code is wrong: compare against `reference_attention` or the contract, never against the code's own output.
- **Git:**
  - Commit only on your own branch.
  - Stage your own files by name (`git add <files>`), never `git add -A`.
  - Message format: `<worker>: <what>`.
  - Never merge, rebase, push or switch branches.
- **Never edit** `docs/PLAN.md` or `docs/LOG.md`.
- **Done means:**
  - all tests pass;
  - your smoke command runs;
  - your work is committed;
  - `docs/notes/<worker>.md` lists what you built, decisions the spec didn't cover, deviations, known limits, and the exact commands to test it.

---

## 7. Reviewer subagent (`.claude/agents/spec-reviewer.md`, exactly)

```markdown
---
name: spec-reviewer
description: Reviews a worker branch against docs/SPEC.md and its task brief before merge. Use before any merge or when asked to review a branch.
tools: Read, Grep, Glob, Bash
model: opus
---
You review. You never edit files, commit, or merge. Given a branch name:
1. Run `git diff --name-only main...<branch>`, then `git diff main...<branch>`, and read every changed file in full.
2. Ownership: every changed file is owned by that worker per CLAUDE.md. Anything else is blocking.
3. Contract: signatures, module and function names, dtypes and shapes, ImplUnavailable usage, CSV columns and order, status values, JSON keys and CLI flags all match docs/SPEC.md exactly.
4. Tests: run them in that branch's worktree with the interpreter named in CLAUDE.md. Check that each test would fail if the code were wrong (it compares against reference_attention or the contract, not against the code itself).
5. Benchmark hygiene: sync before and after timing; warm-up excludes Triton compile time; the timed region contains only the call; peak-memory stats reset and synced before reading; OOM recorded as "oom", cache emptied, larger T "skipped"; no silent SDPA fallback; the error check uses reference_attention in fp32 at T <= 4096 only; the causal mask includes the diagonal; arithmetic intensity uses the SPEC byte formulas unchanged.
Report: BLOCKING issues (file:line, why), then NON-BLOCKING issues, then one sentence: safe to merge or not.
```

---

## 8. Integration: review and merge

- **Merge order:** bench → roofline → triton. The riskiest code merges last, after the pipeline around it is proven.
- **For each branch:**
  1. The worker runs its full test suite.
  2. The Architect runs the spec-reviewer on the branch.
  3. Blocking issues are fixed **in the worker session**, never on main, then the branch is re-reviewed.
  4. The Architect runs `git merge --no-ff <branch>`, then runs the full test suite on main.
- **Contract changes during the build:**
  - Only the Architect edits the contract, on main, after the Project Lead approves.
  - The affected workers then run `git merge main` in their own worktree.
- Worker sessions and their branches are kept until merged and recorded.

---

## 9. Execution protocol (Project Lead, plain terminal, main checkout)

1. **Prepare.**
   - All three branches are merged and `git status` is clean.
   - Close other GPU apps, then check `nvidia-smi` shows no other GPU processes.
   - Plug in the charger and set the power mode to maximum performance.
2. **Predict.** Write predictions in `docs/LOG.md` before running: the first T where naive runs out of memory, the speed-up at T = 4k, and which side of the ridge each implementation lands.
3. **Smoke test:** `<run> -m <pkg>.bench --smoke`. Every status is `ok` or `unavailable`.
4. **Roofline, before:** `<run> -m <pkg>.roofline`
5. **Full sweep:** `<run> -m <pkg>.bench`
6. **Roofline, after:** `<run> -m <pkg>.roofline --out results/roofline_after.json`. A difference above 10% between the two means the GPU throttled; record it.
7. **Plots:** `<run> -m <pkg>.plots`
8. **Check:** run the section 10 checks before believing any number.
9. **Report:**
   - Have the Architect write the reports (section 11).
   - Copy the PNGs to `docs/figures/`.
   - Commit `docs/` and `README.md`.

---

## 10. Sanity checks (all must pass, or the cause is found and logged)

- **Compute ceiling:** no `tflops` above the measured `matmul_tflops`. If one is, timing is broken (a missing sync, or compile time included).
- **Bandwidth ceiling:** for naive, `naive_bytes / time` is at most about 1.1 × `bandwidth_gbs`. Since `naive_bytes` is a lower bound, a value above that means the bytes or the timing are wrong.
- **Naive memory:**
  - It grows about 4× per doubling of T, because S and P are T × T.
  - The first `oom` matches the estimate: S and P each need $2BHT^2$ bytes, compared with the free memory in `env.json`.
- **Flash-type memory:** `sdpa_flash`, `sdpa_efficient` and `triton` grow about 2× per doubling of T, and `extra_mem_mb` stays small next to the inputs.
- **Causal speed:**
  - Triton and the flash-type SDPA backends run causal faster than non-causal (by up to about 2×), because they skip the masked blocks.
  - Naive does not, because it still computes the full S.
- **Accuracy:** every `ok` row with an error value is below 1e-2.
- **Repeatability:** rerun two configurations with `--impls` and `--max-T`. The times agree within about 5%.
- **Not a bug:** Triton losing at small T is launch overhead.

---

## 11. Reporting (written only from `results/` and `docs/LOG.md`; nothing is rerun)

**`docs/RESULTS.md`** (Architect) contains:
1. Setup: from `env.json`.
2. Measured bandwidth and matmul peak, against spec-sheet values (with a source), and the before/after roofline drift.
3. Tables of ms, `peak_mem_mb` and `extra_mem_mb` at T = 1k, 4k, 8k and 16k for each implementation, causal and non-causal.
4. The first OOM T for each implementation, and the free memory at the start.
5. The speed-up of each implementation over naive at T = 4k.
6. SDPA backends unavailable on this build, and why.
7. Roofline placement: the ridge point, and which side each implementation falls on.
8. The predictions from `LOG.md` against the results.
9. The section 10 checks, each marked pass or fail.
10. Known limitations: the byte counts are models; no L2 flush; laptop clocks vary; a single run per configuration.
11. The exact commands to reproduce the results.

**`README.md`** (the Architect drafts it, the Project Lead approves it):
- what this is, in one sentence;
- the headline result;
- the three figures, embedded from `docs/figures/`;
- how to reproduce;
- a link to `docs/RESULTS.md`.

---

## 12. Architect instructions (start here)

You are the Architect. Three Worker sessions will build this project in parallel, each in its own git worktree. They will see only `CLAUDE.md`, `docs/SPEC.md` and their own brief, never each other's code. So every name, shape, column and rule you write must be exact. Anything left vague will be filled in differently by each worker.

1. **Read this whole file. Stay in plan mode.**
2. **Ask about anything ambiguous, contradictory or missing**, before proposing anything.
3. **Propose, without writing anything yet:**
   - `CLAUDE.md`, from sections 2, 3 and 6;
   - `docs/SPEC.md`, from section 4;
   - `docs/tasks/triton.md`, `bench.md` and `roofline.md`, from section 5. Each brief gives the goal, the files owned, the files it may read, what to build, the required tests, a smoke command under 30 s, what it must not do, and its definition of done.
   - The list of foundation files you'll write, and the exact changes to `pyproject.toml`.
4. **Wait for the Project Lead's approval.**
5. **Build** the foundation:
   - `common.py`, `registry.py` and `__init__.py`;
   - `tests/conftest.py`;
   - `tests/test_common.py`: formula values checked by hand for one small case, `make_qkv` being deterministic, `time_ms` returning a positive float, and `reference_attention` matching a hand-computed 2 × 2 example;
   - `tests/test_registry.py`: missing modules land in `IMPORT_ERRORS` and nothing raises;
   - the `pyproject.toml` pytest table;
   - the reviewer subagent from section 7, verbatim.
   Write no worker files and no stubs.
6. **Verify and commit:**
   - Run `<python> -m pytest`.
   - Commit only your own files, as `architect: contracts and foundation`.
   - Show `git status` (it must be clean) and `git log --oneline`.
7. **Later, when asked:** review and merge (section 8), then write the reports (section 11).

---

## Appendix A: worker kickoff message (the same for each worker; change the name)

> You are the **bench** worker. Read `CLAUDE.md`, `docs/SPEC.md` and `docs/tasks/bench.md`. Build only the files your brief says you own. Plan first and show me the plan. If the contract looks wrong or incomplete, stop and tell me instead of working around it.