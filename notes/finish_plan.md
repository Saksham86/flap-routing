# Finish plan: 23 Nov → submission 5 Dec 2026 (12 days)

_Written 2026-11-23, after the edge device turned out to be an original Jetson Nano 4 GB. **§1 and §3 superseded on 2026-11-27** by `notes/jetson_plan.md`: one nested weight set instead of separate files per variant (deployment mode A on the device)._

## 1. The Jetson Nano 4 GB problem and the solution

**Problem.**
- The original Nano runs JetPack 4 (Ubuntu 18.04, Python 3.6, CUDA 10.2). Our PyTorch/transformers stack
  needs Python ≥ 3.10 and torch ≥ 2.5, so it cannot be installed there.
- The unpruned model needs 3.42 GB at fp16, which is more than the board's free memory (4 GB shared by CPU and GPU).

**Solution.** Run the variants with **llama.cpp**, the standard on-device LLM runtime, on the Nano's
4-core Cortex-A57 CPU, with 8-bit weights (Q8_0).

| Point | Detail |
|---|---|
| Our pruned shapes work | llama.cpp's `deci` architecture (built for NVIDIA's NAS-pruned Llama models) reads a different number of heads and FFN channels **per layer** and applies optional `attn_output` / `ffn_down` biases. That is exactly a FLAP plan: per-layer widths + bias compensation. Checked in the llama.cpp source (`src/models/deci.cpp`, `llama-hparams.cpp`), 2026-11-23. |
| No layer is fully pruned | min. kept heads 5, min. kept FFN channels 2,823 (FLAP-35%). Fully pruned layers would have needed a workaround (deci skips their bias). |
| Q8_0 needs widths divisible by 32 | FFN widths are padded with zero channels to the next multiple of 32 (≤ 31 per layer). The model's output is unchanged: a zero channel contributes exactly 0. |
| Memory (8-bit) | unpruned ≈ 1.82 GB, FLAP-10/20/35% ≈ 1.65 / 1.48 / 1.22 GB. Each fits on the Nano; all four together (≈ 6.2 GB) do not. |
| Accuracy | Taken from the fp16 outcome matrix, as before. Validity is checked, not assumed: (a) the exported model reproduces the HF model's WikiText2 perplexity; (b) 8-bit vs 16-bit agreement (perplexity / KL divergence); (c) live answers on the Nano vs replay on a sample of test questions. |
| GPU not used | JetPack 4's CUDA 10.2 is not supported by current runtimes, and the unpruned model does not fit in fp16. Stated as a limitation. |

**What the Nano then measures:**
- latency per variant: prefill at 32–512 tokens and decode, batch 1, three rounds, fresh process per run, with clocks locked;
- energy per query from the module's own power monitor (`POM_5V_IN`, INA3221), with idle power subtracted;
- model load time per variant: the cost of deployment mode C (swap on demand), the only mode that fits in 4 GB;
- router overhead on the A57 CPU;
- a short live run of router + llama.cpp on test questions.

**What it means for the thesis:**
- The edge claim rests on a real 4 GB / 10 W device.
- The memory argument becomes concrete: mode B (all variants resident) does not fit, mode C does.
- On a weak CPU, cost grows with model size even for short multiple-choice prompts, so the cost gradient that the T4 lacked (the main reason run 1 found nothing) is present. On the laptop CPU, FLAP-35% was 24–39% cheaper at 64-token prompts.

## 2. What "positive outcome" can and cannot mean
- **Cannot:** choosing settings or criteria after seeing test results until routing "wins". S1–S3 are pre-registered and evaluated on test once. A result obtained by tuning on test would not survive the viva.
- **Can (and is likely):**
  - RQ1: FLAP gives a measured accuracy–cost ladder on a real edge device, with latency, energy and memory per level.
  - RQ4: deployment under a 4 GB budget.
  - RQ2/RQ3 answered either way: S2/S3 say whether content or task type is what a router needs.
- **Fair reasons to expect better routing results than run 1:**
  - a real cost gradient on CPUs;
  - the generation guard removes GSM8K's dominance;
  - paired targets with less noise.

## 3. Scope (to fit 12 days)
| Keep | Drop or describe only |
|---|---|
| P3b (pre-registered), with cost models: laptop CPU (primary), Jetson Nano (edge), T4, parameter ratio | P4 shared-weight runtime (mode A): design and memory arithmetic only; llama.cpp cannot share weights between variants |
| Jetson measurements (§1) + live check on the Nano | P6 cascade beyond what is already measured |
| P5 figures/tables from `results/` by script | P7: only ablations P3b already produces (hard vs soft targets, feature sets); no second model, no RouterBench-difficulty router |
| Thesis chapters | |

## 4. Schedule
| Dates | Claude (laptop) | You |
|---|---|---|
| 23–24 Nov | GGUF exporter (deci, zero-padding) + tests; Nano session driver (llama-bench, energy, load time) + tests; P3b support for a Jetson cost model; pre-registration amendment | Laptop: Max processor state 99% → CPU session (1 h). Nano: headless, MAXN, fan, Docker check, llama.cpp build (commands provided) |
| 25–26 Nov | Export + validate the 4 GGUFs on the laptop; P3b val-only dry run | Copy GGUFs to the Nano; Nano session (1–2 h); overhead + live check |
| 27 Nov | Import; P3b final run (test evaluated once, all cost models) | Clean commit |
| 28–29 Nov | P5 figures and tables; STATUS | Review |
| 30 Nov – 4 Dec | Draft chapters from results and notes | Edit, supervisor check |
| 5 Dec | | Submit |

## 5. Downloads needed (need your OK)
- `gguf` Python package from PyPI (llama.cpp's own GGUF writer; a version at least 2 weeks old) into `.venv`.
- llama.cpp, a release at least 2 weeks old (not the builds published today):
  - the prebuilt Windows CPU zip (`llama-b<N>-bin-win-cpu-x64.zip`, ≈ 24 MB) for validation on the laptop;
  - the same tag's source archive for building on the Nano. The prebuilt arm64 build may use CPU instructions
    the A57 lacks, so the Nano builds from source.
