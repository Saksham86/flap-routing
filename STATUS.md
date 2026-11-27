# STATUS

_Last updated: 2026-11-27_

## Phase overview
| Phase | State | Exit criterion met? |
|---|---|---|
| P0 Setup | **Done** (Colab exit run 2026-10-19) | Yes |
| P1 FLAP port + ladder | **Done on the T4** (sweep, baselines, in-domain-calibrated plans). Laptop-CPU timings of October are INVALID/PRELIMINARY; a controlled session (`scripts/p1_cpu_session.py`) is ready to run | No: the CPU cost model is missing |
| P2 Query pool + outcomes | **Done** on test (7 pruned variants) and on train/val for the router ladder (notebook 7c, outputs on Drive only) | Yes (headroom report in the mid-sem report) |
| P3 Routers | **Run 1 done, negative** (below). **P3b** (pre-registered re-run) implemented and tested on branch `p3b-router-fix`, not run | No |
| P4 Runtime + pipeline | **Nested runtime built** (llama.cpp b12273 + patch), verified on the laptop; Jetson measurement session ready (dry-run end to end) | No: needs the Nano session (live vs replay, acceptance check) |
| P5 Evaluation | Jetson Nano tooling ready; waiting for: clean-commit ladder/export, Colab cell 7e, Nano session | — |
| P6 Cascade | Query-level (offline) and token-level (CPU) cascades measured: neither saves cost | — |
| P7 Ablations + thesis | Mid-sem report done (2026-10-21) | — |

GPU-hours were not logged per run after P0; the run directories record start times.

## P4/P5 — Jetson Nano 4 GB edge deployment (2026-11-27, branch `p3b-router-fix`, uncommitted)
- Design and validity: `notes/jetson_plan.md`; your steps: `notes/jetson_runbook.md`; pre-registration change 3.
- Nested runtime: one 8-bit (Q8_0) GGUF holds all four variants as prefix slices (1.82 GB vs 6.17 GB for separate
  files); `third_party/llama.cpp/qacr-nested.patch` (8 files) + `qacr-bench`. Deployed ladder `flapnest_0.10/0.20/0.35`
  (FLAP in-domain scores, MLP widths rounded to multiples of 64).
- Dry runs on the laptop (uncommitted code, `.deps/scratch/`, not results):
  - ladder: achieved ratios 0.0999 / 0.2001 / 0.3496; rounding changed 181 / 158 / 321 of ~170k kept channels;
  - nested file == stand-alone pruned files, bit for bit (Q8_0 and F16), all variants;
  - F16 nested vs HF fp32 with the plans: top-1 99.8–100%, KL ~1e-6 (the patch is exact);
  - Q8_0 vs F16: KL 0.004 at positions > 0; Q8_0 llama.cpp vs HF fp16 on 175 MC test questions (unpruned): 64.6% vs
    64.6%, same answer 97.1%;
  - all 175 exported prompts match the P2 prompt hashes; all seven session steps run end to end.
- Tests: full suite passes (new: `tests/test_nested.py`, `tests/test_jetson_power.py`, `tests/test_nano_session.py`).
- Toolchain on the laptop (git-ignored `.deps/`): llama.cpp b12273 source, llvm-mingw 20261104, cmake 3.31.6 + ninja
  (venv), sentencepiece 0.2.0 and py7zr 0.22.0 (venv).
- Next: clean commit → official ladder / export / verify / query export / Q8_0 test scoring on the laptop; Colab cell 7e
  (~5 GPU-h); Jetson setup and session (runbook); then P3b with the Jetson cost model.

## P3b — pre-registered router re-run (2026-11-17, branch `p3b-router-fix`)
- Pre-registration: `notes/p3b_preregistration.md` (diagnosis of run 1, fixed changes, success criteria S1–S3).
- Code: `src/qacr/router/paired.py` (downgrade-loss estimators), `TokenEmbeddingEncoder` and `PCAProjector` in
  `src/qacr/router/features.py`, `guarded` / `bootstrap_compare` in `src/qacr/router/policy.py`,
  `scripts/p3b_routers.py` + `configs/p3b_routers.yaml`, `scripts/p1_cpu_session.py` + `configs/p1_cpu_session.yaml`.
- Tests: 98 passed, 1 skipped (new: `tests/test_paired.py`, `tests/test_cpu_session.py`), including a check that
  every choice is identical when the test labels are flipped.
- Measured locally (laptop CPU, batch 1): router features cost **0.10 ms/query** (SmolLM2 token-embedding mean)
  and **9.0 ms/query** (MiniLM), against 22–32 ms for MiniLM on Colab's CPU in run 1.
- Needed before running P3b:
  1. the four `p3_trainval_*` folders from `MyDrive/qacr/results/p2/` copied into `results/p2/`;
  2. the CPU session (about 40–60 min, mains power, laptop idle), then `profiles.CPU_laptop.dir` set in
     `configs/p3b_routers.yaml`;
  3. a clean commit, then `python scripts/p3b_routers.py --config configs/p3b_routers.yaml` on the laptop.

## P3 — Routers, run 1 (`results/p3/20261109-152332_routers`, clean commit d0e479b)
- Ladder: unpruned + in-domain FLAP 10/20/35%. Train on train; hyper-parameters, Platt scaling and operating
  points on val; replayed once on test.
- Accuracy per split agrees within ~1 pt (unpruned 63.6 / 63.7 / 64.1% train / val / test).
- **Result: no router above the hull on the T4.** Task table at iso-1pt: −0.49 pts, 0.2% saving. The learned
  routers (LR, MLP, kNN, RouterBench) cost 7–11% *more* than the unpruned model (MiniLM overhead 22–32 ms on
  Colab's CPU ≈ the T4 cost of a whole multiple-choice question). Val Brier 0.215 (task table) to 0.238.
- Under the parameter-ratio reference the task table reached +3.2 pts over the hull, but by sending GSM8K to
  FLAP-10% (7.5% of queries; GSM8K accuracy 31.8% → 12.9%). GSM8K is 93% of the unpruned model's total T4 cost.
- Diagnosis and fixes: `notes/p3b_preregistration.md`.
- Caveat: the ladder was chosen after seeing test results in P2, so router results on test are not fully blind to that choice.

## P0 — Setup

### Done (verified locally: Windows 11, Python 3.12.3, torch 2.7.0 CPU)
- Repo scaffold, `pyproject.toml`, package `qacr`.
- Pinned `requirements.txt`:
  - Every version is ≥ 2 weeks old.
  - Installed together in a clean venv; `pip check` reports no conflicts among them.
  - torch is intentionally unpinned, so Colab's CUDA build is used.
- Utilities:
  - config loader with `--set` overrides and `${ENV}` expansion;
  - seeding;
  - run directories (config/meta/env/pip-freeze snapshot, atomic JSON writes, safe resume);
  - logging;
  - NVML energy meter (counter + sampler, degrades gracefully without a GPU).
- Pruned-shape smoke test:
  - Confirms transformers 5.17 runs Llama layers with different head/channel counts per layer plus compensation biases.
  - The masked and physically pruned models give identical logits (max diff 9e-8) and identical greedy generation, for both eager and sdpa attention.
  - A deliberately broken bias makes it fail, so the test is not vacuous.
- `scripts/p0_hello_gpu.py`:
  - Ran end to end on the local CPU and PASSED.
  - The Hub check re-confirmed the SmolLM2-1.7B config: 24 layers, 32/32 heads, hidden 2048, MLP 8192, no bias, tied embeddings.
- `scripts/import_results.py` brings Colab result zips into `results/`, with zip-slip protection and no silent overwrite.
- `notebooks/run_colab.ipynb`: mount Drive → clone/pull (private repo via the `GH_TOKEN` Colab secret) → install → **pytest** → run → summary + zip download.
- Tests: **12/12 pass** (`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest`).
- `thesis/related_work_notes.md`: 18 references, metadata verified via the arXiv API and the PDFs' DOIs.

### P0 exit run (Colab, Tesla T4) — run `results/p0/20261019-144313_hello_gpu` (values as printed by the notebook; zip to be imported)
- All checks passed: seeding reproducible; pruned-shape smoke test passed on CUDA in fp32 and fp16, eager and sdpa (fp16 max logit diff 0.0); Hub config matches the plan.
- NVML energy counter supported. It agrees with the 20 ms power sampler to within 1.7% (idle: 30.21 J vs 30.72 J over 3.0 s) and 1.1% (fp16 matmul load: 692.4 J vs 700.0 J over 10.0 s).
- Idle power 10.2 W; matmul load mean 69.7 W (max 82.2 W); fp16 4096x4096 matmul: 23.6 TFLOPS.
- Colab runtime: Python 3.13.

### Remaining for the P0 exit (historical)
1. User creates a **private GitHub repo** and pushes this repo (commands in the chat).
2. User runs `notebooks/run_colab.ipynb` on a **T4** with the default P0 settings.
3. Exit = `hello.json` with `"passed": true` on Drive, `checks.nvml.ok = true`, and the counter support recorded. Then import the zip into `results/p0/`.

### What to look at in the Colab output
- `checks.nvml.counter_supported`: decides whether energy uses the NVML counter (preferred) or the sampler.
- `checks.matmul.energy.counter_joules` vs `sampled_joules`: should agree within ~10%. If they don't, the sampler interval or counter granularity needs attention before P1 profiling.
- `checks.pruned_shapes_*_float16`: the logit match must hold on CUDA fp16.

## P2 — Query pool + outcome matrix (branch `p2-query-pool`)

### Done (CPU, verified locally)
- **Query pool** `data/p2/query_pool.parquet`: **19,242 queries**, seed 2026, built from lm-eval 0.4.13's own task objects. Run record: `results/p2/20261013-142932_build_pool/` (clean commit).

  | task | eval docs | kept | train / val / test | primary metric | shots |
  |---|---|---|---|---|---|
  | arc_easy | 2376 | 2376 | 1426 / 475 / 475 | acc | 0 |
  | arc_challenge | 1172 | 1172 | 703 / 234 / 235 | acc_norm | 0 |
  | hellaswag | 10042 | 4000 (cap) | 2400 / 800 / 800 | acc_norm | 0 |
  | winogrande | 1267 | 1267 | 760 / 253 / 254 | acc | 0 |
  | piqa | 1838 | 1838 | 1103 / 368 / 367 | acc | 0 |
  | boolq | 3270 | 3270 | 1962 / 654 / 654 | acc | 0 |
  | mmlu | 14042 (105 exact dupes dropped) | 4000 (cap, by subject) | 2397 / 803 / 800 | acc | 0 |
  | gsm8k | 1319 | 1319 | 791 / 264 / 264 | exact match, flexible-extract | 5 |
  | **total** | | **19,242** | **11,542 / 3,851 / 3,849** | | |

  - Splits are stratified per task (and per MMLU subject).
  - Splits are deterministic: rebuilt twice, identical, and a task's split does not depend on which other tasks are built.
  - Each row stores lm-eval's doc hash. The dataset Hub commit shas are in `manifest.json`, and publishing refuses if any is missing.
- **Outcome pipeline** `scripts/p2_outcomes.py` (one variant per run, resumable per task). Verified end to end on CPU with SmolLM2-135M:
  - every per-sample check passes (doc hash; recomputed acc/acc_norm equal lm-eval's; per-task mean equals lm-eval's aggregate);
  - two runs are **bit-identical**: same prompts, including the GSM8K 5-shot exemplars, same outcomes, log-likelihood diff 0.0.
- **RouterBench external labels** `data/p2/routerbench_labels.parquet`: **10,420 queries**.

  | task | matched |
  |---|---|
  | HellaSwag | 4000/4000 |
  | Winogrande | 1267/1267 |
  | ARC-C | 1172/1172 |
  | MMLU | 3981/4000 (19 ambiguous duplicates left unlabelled) |
  | GSM8K | 0 — RouterBench used the GSM8K **train** split (7,450/7,473 train questions found, 0/1,319 test) |
  | ARC-E, PIQA, BoolQ | none — not in RouterBench |

  The pickle is loaded only through a whitelisted unpickler (11 pandas/numpy globals), pinned to revision `78402148` and SHA-256 `ba4f77f1…`.
- Tests: **34 passed** (+1 opt-in real-file test, skipped unless QACR_ROUTERBENCH_PKL is set).

### Problems found and fixed during P2 (each now has a test)
1. lm-eval 0.4.13 maps `samples=` results back by position, which is only correct for **sorted** indices. The script enforces sorting, and the parser cross-checks doc hashes.
2. RouterBench **shuffles answer options** relative to the source datasets. Order-sensitive matching had silently matched only ~4% (Winogrande exactly 50%). Keys are now order-invariant.
3. RouterBench GSM8K prompts are `[exemplars, question]` lists, which caused 7,450 parse failures. Fixed.
4. Run provenance recorded `dirty: true` for every run made inside the repo, because `results/` was counted. Fixed; the fix needs to reach `main` too (see below).
5. Mixed column types (gold int vs str) broke the combined parquet. Outcomes now use one fixed schema.

### Decisions made in P2 — please confirm (they define "correct")
- Multiple-choice tasks are **0-shot**, as in the FLAP / LLM-Pruner papers.
- Primary metric: **acc_norm** for HellaSwag and ARC-Challenge, **acc** elsewhere. Both are stored.
- GSM8K: **5-shot** (lm-eval default). Correct = **flexible-extract** exact match, which is more robust to the format drift pruning may cause; strict-match is stored too. Generation is capped at **256 tokens**.
- Caps: MMLU and HellaSwag **4000** each.

### Next (GPU, Colab — after the P0 exit passes)
- **v0 outcome run.** Notebook settings:
  - `BRANCH = "p2-query-pool"`
  - `SCRIPT = "scripts/p2_outcomes.py"`
  - `CONFIG = "configs/p2_outcomes.yaml"`
  - `EXTRA = "--set require_gpu=true"`
- Expected load: ~59k log-likelihood requests plus 1,319 GSM8K generations. My guess is ~30–60 min on a T4; the run will measure it.
- Sanity check: v0 scores should land near SmolLM2-1.7B's published base scores.
- v1–v3 run the same way once P1 produces FLAP checkpoints (`variant.kind: flap`). Then build the outcome matrix and the **headroom report** (decision gate).

## Open issues / decisions
- **Edge device**: Waveshare Jetson Nano 4 GB (module type to be confirmed by `scripts/jetson_check.sh`). CPU inference with llama.cpp, 8-bit weights, nested runtime (notes/jetson_plan.md).
- Venues unconfirmed for RouterBench, RouteLLM, RAP, ConsRoute; cite the arXiv versions until checked (see `thesis/related_work_notes.md`).
- The proposal .docx still describes v1; the v2 rewrite is paused (pipeline diagram v2 already drawn).
- The local machine's global site-packages has a broken `faker` pytest plugin and an old `requests`/`urllib3` combination. Both are harmless to us but explain the `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` flag.
