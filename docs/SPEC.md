# SPEC: the contract (exact; change only via the Architect)

Package `experiments` in `src/experiments/`. `<python>` = C:/Python/Experiments/.venv/Scripts/python.exe.
Units everywhere: `*_mb` = MiB (2^20 bytes); GB/s = 10^9 bytes/s; TFLOP/s = 10^12 FLOP/s; `ms` = milliseconds.

## 1. Attention interface

    def attention(q, k, v, causal: bool, sm_scale: float) -> torch.Tensor

- q, k, v: shape (B, H, T, D), torch.float16, contiguous, on CUDA, requires_grad=False.
- Returns: same shape and dtype as q.
- causal=True: query i attends to keys 0..i (diagonal included).
- Cannot run on this build/GPU/shape → `raise ImplUnavailable(reason)`. Never fall back silently to another path.

| key | module | function |
|---|---|---|
| naive          | experiments.attn_naive  | attention |
| sdpa_flash     | experiments.attn_sdpa   | attention_flash |
| sdpa_efficient | experiments.attn_sdpa   | attention_efficient |
| sdpa_math      | experiments.attn_sdpa   | attention_math |
| triton         | experiments.attn_triton | attention |

Known on this machine: sdpa_flash raises ImplUnavailable ("Torch was not compiled with flash attention"). Expected; not a bug.

## 2. registry.py

- `SPECS: list[tuple[str, str, str]]` = the table above as (key, module, function), in table order.
- `load(specs) -> tuple[dict[str, Callable], dict[str, str]]`: for each spec, `importlib.import_module` + `getattr`
  inside `try/except Exception`; success → impls[key]; failure → errors[key] = f"{type(e).__name__}: {e}",
  first line only, at most 200 chars. Never raises. impls keeps table order.
- Module level: `IMPLS, IMPORT_ERRORS = load(SPECS)`.
- Consumers read `registry.IMPLS` / `registry.IMPORT_ERRORS` as module attributes **at call time**
  (never `from experiments.registry import IMPLS`), so tests can monkeypatch them.
- Before workers merge, every key is in IMPORT_ERRORS. Tests must allow that.

## 3. common.py

- `class ImplUnavailable(Exception)`.
- `make_qkv(B, H, T, D, seed, device="cuda", dtype=torch.float16) -> tuple[q, k, v]`:
  `g = torch.Generator(device=device); g.manual_seed(seed)`, then q, k, v drawn in that order with
  `torch.randn((B, H, T, D), generator=g, device=device, dtype=dtype)`. Standard normal, contiguous, deterministic.
- `reference_attention(q, k, v, causal, sm_scale) -> Tensor`: float32 PyTorch on q's device.
  S = (q.float() @ k.float()ᵀ)·sm_scale; if causal, positions j > i set to -inf; softmax(dim=-1); @ v.float().
  Returns float32. The single ground truth for every correctness check.
- `attention_flops(B, H, T, D, causal) -> int` = 4·B·H·T²·D, integer-halved (`// 2`) when causal.
- `naive_bytes(B, H, T, D) -> int` = 2·(4·B·H·T·D + 4·B·H·T²). Lower bound: Q,K,V read, S write+read, P write+read, O write.
- `flash_bytes_ideal(B, H, T, D) -> int` = 2·4·B·H·T·D. Q,K,V read once, O written once; real traffic is higher.
- Bytes are the same for causal and non-causal. Arithmetic intensity = attention_flops / bytes, no other factor.
- `time_ms(fn, warmup=5, reps=20) -> float`: `torch.cuda.synchronize()`; `warmup` untimed calls (absorbs Triton JIT);
  synchronize; for each rep a fresh start/end `torch.cuda.Event(enable_timing=True)` pair recorded around `fn()` only;
  synchronize; return the median (`statistics.median`) of the `reps` elapsed times, in ms.

## 4. Sweep (bench)

- B=1, H=8, D=64, sm_scale = 1/sqrt(D) = 0.125.
- T ∈ [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]; causal ∈ [False, True].
- Loop order: impl (registry table order, filtered by --impls), then causal (False before True), then T ascending.
- Impl keys in IMPORT_ERRORS still get one row per (causal, T): status `unavailable`, note = the import error.

For each (impl, causal, T):

1. `q, k, v = make_qkv(B, H, T, D, seed=0)`; `base = torch.cuda.memory_allocated()`.
2. `ms = time_ms(lambda: impl(q, k, v, causal, sm_scale), warmup, reps)`.
3. `torch.cuda.reset_peak_memory_stats()`; `out = impl(q, k, v, causal, sm_scale)`; `torch.cuda.synchronize()`;
   `peak = torch.cuda.max_memory_allocated()`; peak_mem_mb = peak/2^20; extra_mem_mb = (peak − base)/2^20.
4. If T ≤ 4096: max_abs_err_vs_ref = `(out.float() − reference_attention(q, k, v, causal, sm_scale)).abs().max().item()`,
   computed after step 3 and using that same `out`. If T > 4096, leave it empty.
5. Failures (the sweep always continues):
   - `torch.cuda.OutOfMemoryError` anywhere in steps 1–4 → `oom`; `torch.cuda.empty_cache()`; every larger T for
     this (impl, causal) → `skipped`, note `after oom at T=<N>`.
   - `ImplUnavailable` → `unavailable`, note = str(e). The next T is still attempted.
   - Any other Exception → `error`, note = `f"{type(e).__name__}: {e}"[:200]`.
6. Drop all references to q, k, v, out (and to any caught exception), then `torch.cuda.empty_cache()`.

- If status is ok and peak_mem_mb > total VRAM in MiB (`torch.cuda.mem_get_info()[1] / 2^20`), note = `peak exceeds VRAM (sysmem fallback?)`.

## 5. Output files (under results/, gitignored)

### bench.csv

- Written with `csv.writer` (`newline=""`, utf-8). The header is exactly:
  `impl,causal,B,H,T,D,ms,tflops,peak_mem_mb,extra_mem_mb,max_abs_err_vs_ref,status,note`
- One row per configuration, written and flushed (`f.flush()`) row by row.
- `causal` is written `True` / `False`. B, H, T and D are ints. Floats use Python `str(float)`. A missing value is the empty string.
- status ∈ {ok, oom, skipped, unavailable, error}.
- ms, tflops, peak_mem_mb and extra_mem_mb are empty unless status == ok. max_abs_err_vs_ref is empty unless status == ok and T ≤ 4096.
- tflops = attention_flops(B, H, T, D, causal) / (ms·1e-3) / 1e12.
- note is empty unless a rule in section 4 sets it.

### env.json (written at sweep start, before any timing; exactly these keys)

| key | value |
|---|---|
| gpu_name | `torch.cuda.get_device_name(0)` |
| gpu_total_mem_mb | float, `mem_get_info()[1]/2^20` |
| gpu_free_mem_mb_at_start | float, `mem_get_info()[0]/2^20`, read before any allocation |
| torch_version | `torch.__version__` |
| torch_cuda_version | `torch.version.cuda` |
| triton_version | `triton.__version__`, or null if triton doesn't import |
| python_version | `platform.python_version()` |
| os | `platform.platform()` |
| driver_version | `nvidia-smi --query-gpu=driver_version --format=csv,noheader` stripped, run with `timeout=5`; null on any failure, timeout included |
| import_errors | `dict(registry.IMPORT_ERRORS)` |
| sdpa_unavailable | {key: reason} for each sdpa_* key in registry.IMPLS whose call on `make_qkv(1, 1, 128, 64, seed=0)`, causal=False, raises ImplUnavailable |
| sweep | {"B", "H", "D", "sm_scale", "Ts", "causal", "impls", "warmup", "reps", "smoke"}: the values actually used |
| timestamp | `datetime.now().astimezone().isoformat(timespec="seconds")` |

### roofline.json (exactly these keys)

`bandwidth_gbs` (float), `bandwidth_method` (str), `matmul_tflops` (float), `matmul_method` (str),
`ridge_flop_per_byte` (float, = matmul_tflops·1e3 / bandwidth_gbs), `gpu_name` (str), `timestamp` (str, same format as env.json).

## 6. Command-line interface (run from the repo/worktree root)

Every CLI module has `main(argv: list[str] | None = None) -> int` (argparse) and `if __name__ == "__main__": raise SystemExit(main())`.
Tests call `main([...])` in-process; they never run a CLI module as a subprocess (`python -m experiments...`). Code under test may call external tools, e.g. `nvidia-smi` for `driver_version`.

- `PYTHONPATH=src <python> -m experiments.bench [--smoke] [--out-dir results] [--impls a,b] [--max-T N] [--causal both|true|false]`
  - --smoke: T ≤ 512, warmup=2, reps=5. --max-T N keeps T ≤ N, and with --smoke the lower limit wins.
  - --impls: comma-separated keys. A key in neither registry.IMPLS nor registry.IMPORT_ERRORS is an argparse error.
  - Default: warmup=5, reps=20. Writes `<out-dir>/bench.csv` and `<out-dir>/env.json`, creating out-dir if it doesn't exist.
- `PYTHONPATH=src <python> -m experiments.roofline [--quick] [--out results/roofline.json]`. Creates the parent dir of --out. --quick is for tests only.
- `PYTHONPATH=src <python> -m experiments.plots [--results-dir results] [--roofline results/roofline.json]`
  - Reads `<results-dir>/bench.csv` and the roofline JSON, plus `<results-dir>/env.json` if it exists.
  - Writes `time_vs_T.png`, `memory_vs_T.png` and `roofline.png` into results-dir at 150 dpi, using the Agg backend.

## 7. Test infrastructure (Architect-owned)

- pyproject `[tool.pytest.ini_options]`: pythonpath=["src"], testpaths=["tests"], markers=["cuda: needs a CUDA GPU"].
- tests/conftest.py: items marked `@pytest.mark.cuda` are skipped when `torch.cuda.is_available()` is False.
  The fixture `results_dir` returns a fresh, existing temp directory (`tmp_path / "results"`).
- Workers write no conftest.py.
