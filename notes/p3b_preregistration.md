# P3b — router re-run: pre-registration

_Written 2026-11-17, before any P3b result exists. Changes after this date are listed at the end, with reasons._

## Why there is a second router run
The first P3 run (`results/p3/20261109-152332_routers`, clean commit d0e479b) found no router above the hull of
fixed variants. Diagnosing it showed that the result was mostly decided by the evaluation design, not by the routers:

1. **No cost gradient on the T4 for the questions a router can route.** Multiple-choice (MC) prompts are short
   (median 53 tokens). At that length the T4 cost of every variant is about the same (unpruned 21.6 ms, FLAP-10% 24.7,
   20% 23.9, 35% 21.3 ms per question), so no routing policy can save anything there.
2. **One task decided the mean cost.** GSM8K is 6.9% of the test questions but 93% of the unpruned model's total
   modelled T4 cost. Under the parameter-ratio reference the only "saving" (task table, +3.2 pts over the hull) came
   from sending GSM8K to FLAP-10% (7.5% of questions), which lowers GSM8K accuracy from 31.8% to 12.9%.
3. **Router overhead larger than the work it routes.** MiniLM features cost 22–32 ms per query on Colab's CPU,
   about the T4 cost of a whole MC question.
4. **The estimators predicted the wrong quantity, from noisy labels.** Each variant's 0/1 correctness was predicted
   separately (val Brier 0.21–0.23, close to a constant predictor). The routing decision depends on the *difference*
   between the cheap and the full variant. Hard 0/1 outcomes are noisy on 2–4-option tasks: the unpruned and
   FLAP-20% outcomes correlate at 0.60, their gold-option probabilities at 0.87. Task type explains under 2% of the
   variance of that difference, so per-query (not per-task) information is what a router needs.
5. The T4 cost model was measured only at prompt lengths ≥ 128, so MC costs were extrapolated.

These diagnostics were computed on the test split (the P2 outcomes) and on the first run's val curves.
That is a forking path: the changes below are motivated by test-split facts. It is mitigated, not removed, by fixing
every choice below now and evaluating on test exactly once. Run 1 is reported unchanged next to run 2.

## What stays the same
- Ladder: unpruned (v0) + in-domain-calibrated FLAP 10 / 20 / 35% (`flaptask_*`). Caveat already recorded: the
  ladder was chosen after P2 test results.
- Query pool, splits, outcome runs (train/val from notebook cell 7c, test from P2), accuracy = primary metric per task.
- Decision rule `π_λ(q) = argmax_v score_v(q) − λ · c̃(q, v)`; λ grid; operating points read off the **val** curve.
- Bootstrap (10k paired resamples), McNemar, 5 MLP seeds.

## What changes (fixed now)
1. **Populations.** The primary population is the **MC questions** (7 tasks). A query without answer options must be
   answered by free generation; a **generation guard** sends every such query to v0 (a format property of the request,
   not the task id). Reported: MC (primary), all questions with the guard, and per task. Accuracy is reported pooled
   and macro (mean over tasks).
2. **Cost models.** Primary: **laptop CPU** (i5-12500H, fp32, batch 1), measured with the new session protocol
   (`scripts/p1_cpu_session.py`): prompt lengths 32/64/128/256/512/1024, two rounds in forward-then-reverse order
   (v0 first and last), each variant in a fresh process, mains power required, drift between rounds reported.
   Secondary: T4 (existing profiles), and the parameter-ratio reference. MC cost = prefill at the lm-eval context
   length (the answer token comes from the prefill logits), as in P2.
3. **Router overhead** is measured on the machine that runs P3b (the laptop CPU), batch 1, per feature set.
4. **Paired targets.** New estimators predict, for each cheaper variant k, the expected loss of downgrading from v0:
   `d_k(q) = s_0(q) − s_k(q)` where `s` is the probability the variant assigns to the gold option under the task's
   primary normalisation (MC), or the 0/1 outcome (generation). The router scores `−d̂_k` (`d̂_0 = 0`).
   Hard targets `Y_0 − Y_k` are an ablation.
5. **Estimators (no task id at inference):**
   - `paired_prior`: task posterior from a text classifier × per-task mean of `d_k` (train). Content infers the task.
   - `paired_hier` (**primary**): `paired_prior` + a ridge model of the residual; ridge strength, and whether the
     residual is used at all, chosen by val mean squared error of `d`.
   - `paired_knn`: kNN mean of `d` among cosine neighbours, shrunk to `paired_prior`; k chosen on val.
   - Reference with the task id: `paired_task_id` (true task × per-task mean). It is the task-oracle bar.
   - The run-1 per-variant routers are re-run unchanged for comparison.
6. **Features.** Feature set for the paired estimators chosen on val (by val MSE of `d`) among: MiniLM + handcrafted;
   SmolLM2's own token-embedding mean (PCA to 128 dims on train) + handcrafted; both. The token-embedding feature
   reuses the model's resident embedding table, so its overhead is a tokenisation and a gather.

## Success criteria (test split, CPU cost model, MC population, operating point `iso_1pt` chosen on val)
- **S1 — routing pays off:** the primary router's cost saving vs v0 has a 95% bootstrap CI above 0, its accuracy
  is within 1 point of v0 (point estimate), and its gain over the hull of fixed variants has a 95% CI above 0.
- **S2 — content beyond task type:** the paired bootstrap CI of (primary router − `paired_prior`) gain over the hull.
  Above 0: per-query content adds value. Containing 0: routing works at the level of the (inferred) task.
- **S3 — no task id needed:** `paired_prior` vs `paired_task_id`, same comparison. Containing 0 or above: the task id
  is not needed.
- Every criterion is reported whatever its outcome, together with T4 and parameter-ratio results and run 1.

## Changes after pre-registration
Every change below was made before any P3b router result existed (P3b had not been run).

1. **2026-11-20 — CPU timing protocol.** Two sessions with the protocol of item 2 were PRELIMINARY (drift above
   the 0.10 tolerance), for two different reasons:
   - `results/p1/20261120-173805_cpu_session`: the first measurement of the session (v0, prompts of 32/64/128
     tokens) was 44/20/11% slower than its repeat; all other quantities agreed within 10% (cold start);
   - `results/p1/20261120-175657_cpu_session` (started right after the first): the last two measurements
     (FLAP 10%, v0) were 13-15% slower at every prompt length and in decode (thermal throttling after ~40 min of
     load; Windows' processor-performance counter ranged 60-108%).

   Changes: turbo boost off (Windows 'Maximum processor state' on mains = 99%; the session refuses to start at
   100% and records the setting at start and end), a 120 s idle cool-down before every measurement after the
   first, and three rounds (forward, reverse, forward) instead of two. Prompt lengths, generation length, warm-up,
   repetitions, the drift tolerance (0.10) and the VALID rule are unchanged. Absolute CPU latencies are therefore
   for a laptop CPU without turbo; routing uses the ratios between variants.
2. **2026-11-20 — Naming of the primary cost model.** The laptop (i5-12500H) is reported as a *consumer-laptop
   CPU*, not as an edge device. It stays the primary cost model for S1–S3. A dedicated edge device (Jetson Orin
   Nano or Raspberry Pi 5, to be confirmed) will be added as a further cost model, with routers and operating
   points chosen on val exactly as for the other cost models.

3. **2026-11-27 — Edge device, deployed ladder and primary cost model** (before any P3b result and before any Jetson
   measurement). The edge device is the Waveshare Jetson Nano 4 GB, running llama.cpp b12273 with the QACR nested
   patch on its CPU with 8-bit (Q8_0) weights (design and validity checks: `notes/jetson_plan.md`). Changes:
   - **Deployed ladder.** On the device the variants are prefix slices of one weight set, which requires MLP widths in
     multiples of 32; the ladder is therefore `flapnest_0.10/0.20/0.35`: the same FLAP scores and ratios as
     `flaptask_*`, with each layer's MLP width rounded to a multiple of 64 (0.1–0.2% of kept channels change). Their
     outcomes are measured on Colab with the unchanged P2 pipeline (train/val/test; notebook cell 7e). v0 is unchanged.
   - **Primary analysis = Jetson.** S1–S3 are evaluated with the Jetson cost model (deployment mode A, measured by
     `scripts/p5_nano_session.py`, a VALID session) on the `flapnest` ladder. The originally pre-registered analysis
     (laptop CPU cost model, `flaptask` ladder) is run unchanged and reported as secondary, together with T4 and the
     parameter-ratio reference. Reason: the laptop is a consumer CPU, not an edge device (change 2), and the thesis's
     edge claim needs a measured edge device.
   - **Test labels under the Jetson cost model.** The deployed model computes Q8_0 log-likelihoods, so test-split
     correctness for the primary analysis comes from the Q8_0 llama.cpp scoring of every MC test question
     (`scripts/p5_score_llamacpp.py`, same prompts as P2, hash-checked). Router training and all val-based choices
     (feature set, hyper-parameters, operating points) use the HF fp16 train/val outcomes of `flapnest_*`, as in P3b.
     The HF fp16 test outcomes are reported next to the Q8_0 ones.
   - **Router overhead** for the Jetson analysis is measured on the Nano's CPU (A57) for the selected feature set.
   - Unchanged: populations, generation guard (generation queries go to the full model), estimators, λ grid,
     `iso_1pt` on val, S1–S3 definitions, bootstrap/McNemar, test evaluated once.
   - Known caveat carried over: the ratios (10/20/35%) were chosen after P2 test results.
