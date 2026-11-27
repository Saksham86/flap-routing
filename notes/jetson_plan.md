# Edge deployment on the Jetson Nano 4 GB: design and validity

_Written 2026-11-27. Replaces §1 and §3 of `notes/finish_plan.md` (separate GGUF files per variant, swap on demand).
Commands: `notes/jetson_runbook.md`._

## 1. The problem the design solves
- The four variants need about 6.2 GB in 8-bit (1.82 + 1.65 + 1.48 + 1.22 GB). The Nano has 4 GB shared by CPU, GPU
  and OS, so only one stand-alone variant fits at a time.
- With separate files, routing a query to another variant means reading 1.2–1.8 GB from storage again (the page cache
  cannot hold the others). One multiple-choice question costs a few seconds of compute on the Nano's CPU, so a swap per
  routing decision would cost more than any saving a router can find. Routing per query is then infeasible on the
  device, and modelling it without the swap cost would be wrong.
- FLAP's variants are **nested**: every head and channel is scored once on the unpruned model and one global threshold
  per ratio decides what is kept, so within a layer each variant keeps the top-n units of one score order. After
  reordering every layer's heads and channels by that order (the function is unchanged), each variant is a **prefix
  slice** of the full weights plus its own compensation biases. This is design D5 of the plan; on a 4 GB device it is
  what makes per-query routing possible at all.

## 2. What was built
| Part | File | What it does |
|---|---|---|
| Aligned nested ladder | `src/qacr/pruning/nested.py`, `scripts/p1_nested_ladder.py` | FLAP masks (in-domain scores of P1, no new calibration) with each layer's MLP width rounded to a multiple of 64 (D3 hardware alignment; heads unchanged). Checks: every variant is a prefix of the importance order, variants are nested, achieved ratio within ±1% |
| GGUF export | `src/qacr/runtime/gguf_export.py`, `scripts/p4_export_gguf.py` | permuted model → llama.cpp's own converter (Q8_0) → one **nested** file (full weights + variant table + per-variant biases) and stand-alone pruned files (deci architecture) cut from the same quantised bytes |
| Runtime | `third_party/llama.cpp/qacr-nested.patch` (llama.cpp b12273, 8 files) | the Llama graph takes prefix views of q/k/v/gate/up rows and attn_output/ffn_down columns for the active variant; KV cache writes/reads only the variant's heads; variant selectable per query (`llama_qacr_set_variant`) or by `QACR_VARIANT` for stock tools |
| Measurement tool | `third_party/llama.cpp/qacr-bench/` | batch-1 prefill/decode latency, live MC scoring, logits dumps, load time; every timed window with wall-clock stamps for energy |
| Device session | `scripts/p5_nano_session.py`, `src/qacr/profiling/jetson_power.py`, `jetson/` | container (Ubuntu 22.04 userland on the Nano's kernel), INA3221 power sampling (20 ms), locked clocks, fresh process per measurement, rounds with drift check |
| Deployment-faithful outcomes | `scripts/p5_export_queries.py`, `scripts/p5_score_llamacpp.py` | lm-eval's exact MC prompts (hash-checked against the P2 runs) scored by the deployed Q8_0 runtime; agreement with the HF outcome matrix |

## 3. Why each choice is not a workaround
- **CPU, not the Nano's GPU.** fp16 weights alone are 3.42 GB and do not fit beside the OS; JetPack 4 ships CUDA 10.2,
  which current runtimes do not support. More importantly, the measured T4 profile shows that pruning did not make
  short multiple-choice queries cheaper on a GPU at batch 1 (overhead-bound), while on CPUs cost follows parameters and
  bytes. The edge CPU is the setting where compression changes cost, i.e. where routing can pay off at all.
- **8-bit weights (Q8_0).** Required by the memory budget, applied identically to every variant, and standard practice
  for on-device LLMs. Its effect is measured, not assumed (§4).
- **Rounding MLP widths to multiples of 64.** Needed because 8-bit weights are stored in blocks of 32 along the sliced
  dimension; it is the hardware alignment planned in D3. The aligned variants are new variants, so their accuracy is
  measured again on Colab (notebook cell 7e) rather than borrowed from the unaligned ones.
- **Patch inside llama.cpp.** The variants read views of one weight set; no weights are copied or padded. The
  stand-alone pruned files contain byte-identical weights, so "nested vs stand-alone" isolates the runtime.
- **Container on the Nano.** Only the userland is newer (compiler, Python); kernel, CPU, clocks and power monitor are
  the host's. The CPU timing is native.

## 4. Validity checks (dry runs on 2026-11-27, laptop, uncommitted code: to be repeated from a clean commit)
| Check | Result (dry run) |
|---|---|
| Ladder: achieved ratio vs requested | 0.0999 / 0.2001 / 0.3496 for 0.10 / 0.20 / 0.35; rounding moved 181 / 158 / 321 channels of ~170k kept; min. heads 15 / 10 / 5 |
| Nested file vs stand-alone pruned files (Q8_0 and F16, all variants) | bit-identical logits |
| F16 nested runtime vs HF fp32 with the plan applied | top-1 agreement 99.8–100%, mean KL ≈ 6–9·10⁻⁷ (positions > 0): the patch implements the plans exactly |
| Q8_0 vs F16 (positions > 0) | mean KL 0.004, top-1 agreement 95.8% (8-bit weights and activations); position 0 (no context, never scored) is far off and reported separately |
| Q8_0 llama.cpp vs HF fp16, unpruned, 175 test MC questions | accuracy 64.6% vs 64.6%; same answer on 97.1%; 2 flips each way |
| Exported prompts vs P2 prompt hashes | 175/175 identical |
| Full session driver (all six steps) | runs end to end on the laptop (no power rail there) |
| Size | nested file 1.822 GB holds all four variants (stand-alone files: 6.17 GB in total) |

## 5. What the Nano measures, and where it goes
| Measurement | Output | Used for |
|---|---|---|
| prefill latency at 16–512 tokens, decode ms/token, per variant, mode A | `profiles.json` (P3b schema), `drift.json`, VALID/PRELIMINARY | RQ1 ladder on an edge device; the **Jetson cost model** for P3b |
| energy per prefill / per decoded token, idle subtracted | `profiles.json` (`net_j`) | J/query, RQ4 |
| nested vs stand-alone speed | `accept.json` | D5 acceptance (±5%) |
| cold/warm time to first prefill per file | `swap.json` | cost of deployment mode C; mode B does not fit (6.17 GB > 4 GB) |
| peak RSS, MemAvailable per process | `state.jsonl`, `*.jsonl` (`vm_hwm_kb`) | memory per deployment mode |
| live answers of 70 test questions × 4 variants, variant switched per query | `live.jsonl` | live vs replay agreement on the device (P4 exit criterion) |

## 6. Outcomes used for routing under the Jetson cost model (pre-registered: notes/p3b_preregistration.md, change 3)
Router training and operating points use the HF fp16 outcomes of the aligned ladder (train/val, Colab). Test-split
correctness under the Jetson cost model uses the **Q8_0 llama.cpp outcomes** (the deployed model, all MC test
questions, laptop), with the HF fp16 test outcomes reported next to it.
