# flashbench: rules for every session

Benchmarks 5 forward attention implementations (naive, 3 SDPA backends, Triton FlashAttention-2)
on an RTX 4050 Laptop (6 GB) against a measured roofline.
Contract: docs/SPEC.md. Your task: docs/tasks/<your-name>.md.

## Environment
- Shell: Git Bash on Windows.
- Python (one shared venv; always this full path): C:/Python/Experiments/.venv/Scripts/python.exe  (below: <python>)
- Run a module from your repo/worktree root: PYTHONPATH=src <python> -m experiments.<module>
- Run tests from your root: <python> -m pytest
- The project is NOT installed in the venv. Code is found only via PYTHONPATH=src / pytest's pythonpath.
- Never: pip install, uv run, uv sync, uv add, uv lock, new venvs, editable installs.
  (uv run/sync in a worktree can build a fresh env with CPU-only torch.) Need a package? Stop and ask.

## Where you work
- Relative paths only. Never edit a file outside your current working tree,
  including the main checkout reached by an absolute path.

## Ownership (edit only your own files; everything else is read-only to you)
| Owner     | Files |
|-----------|-------|
| Lead      | docs/PLAN.md, docs/LOG.md, docs/figures/, README.md, requirements.txt, uv.lock, .python-version, .gitignore, .claude/settings.json |
| Architect | CLAUDE.md, docs/SPEC.md, docs/tasks/*.md, docs/RESULTS.md, .claude/agents/spec-reviewer.md, pyproject.toml ([tool.pytest.ini_options] only), src/experiments/{__init__,common,registry}.py, tests/{conftest,test_common,test_registry}.py |
| triton    | src/experiments/attn_triton.py, tests/test_attn_triton.py, docs/notes/triton.md |
| bench     | src/experiments/{attn_naive,attn_sdpa,bench}.py, tests/test_{attn_naive,attn_sdpa,bench}.py, docs/notes/bench.md |
| roofline  | src/experiments/{roofline,plots}.py, tests/test_{roofline,plots}.py, docs/notes/roofline.md |
| nobody    | results/ (gitignored): written only by the Lead's runs; tests and smoke commands write to temp dirs |
A file not in this table belongs to the Lead. Need one created or changed? Ask first.

## Contract
- docs/SPEC.md, common.py, registry.py, conftest.py and pyproject.toml change only through the Architect.
- If the contract looks wrong or incomplete: stop and say what and why. Don't work around it.

## GPU
- Workers: tests and smoke commands only, each under 30 s.
- No session runs the full sweep or the roofline measurement. The Project Lead runs them.

## Tests
- Write only to temp directories (use the `results_dir` fixture or tmp_path). GPU tests use the `cuda` marker.
- A test must fail if the code is wrong: compare against reference_attention or SPEC, never against the code's own output.
- No conftest.py of your own.

## Git
- Commit only on your own branch. Stage your files by name (`git add <files>`), never -A.
- Message format: "<worker>: <what>".
- Never merge, rebase, push or switch branches. Only the Architect merges, after spec-review.
- Nobody edits docs/PLAN.md or docs/LOG.md.

## Done
- All tests pass, your smoke command runs, your work is committed, and docs/notes/<worker>.md lists:
  what you built, decisions SPEC didn't cover, deviations, known limits, exact commands to test it.
