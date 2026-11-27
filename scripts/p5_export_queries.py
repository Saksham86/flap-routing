"""P5 (CPU, laptop): export lm-eval's exact multiple-choice requests as token ids for llama.cpp scoring.

lm-eval 0.4.13 builds the prompts (same task objects, sorted doc lists, 0-shot, same seeds as scripts/p2_outcomes.py)
with a recording model that answers nothing; each (context, continuation) pair is then tokenised exactly as
lm-eval's HFLM does it (_encode_pair: trailing spaces of the context move to the continuation; the continuation is
the suffix of the jointly tokenised string). Every prompt is checked against the ``prompt_hash`` stored in a P2
outcome run (the HF runs that produced the outcome matrix), so llama.cpp scores the very same prompts.

Output: <models_dir>/<name>.jsonl, one line per question:
  {"id", "task", "metric", "gold", "lm_choices", "ctxs": [[ids], ...], "conts": [[ids], ...], "prompt_hash"}
(one context per option; identical for every task except Winogrande)
and results/p5/<run_id>/export.json (counts, hash check, token-length statistics).

Usage: python scripts/p5_export_queries.py --config configs/p5_export_queries.yaml [--set selection.per_task=25 --set name=nano_live]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qacr.common.config import load_config  # noqa: E402
from qacr.common.logging_utils import close_logger, get_logger  # noqa: E402
from qacr.common.run import start_run  # noqa: E402
from qacr.data.tasks import DEFAULT_SPECS, MC  # noqa: E402


def encode_pair(tok, context: str, continuation: str) -> tuple[list[int], list[int]]:
    """lm-eval 0.4.13 HFLM._encode_pair for a causal model without an added BOS token."""
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole = tok(context + continuation, add_special_tokens=False)["input_ids"]
    ctx = tok(context, add_special_tokens=False)["input_ids"]
    return ctx, whole[len(ctx):]


def make_recorder():
    from lm_eval.api.model import LM

    class Recorder(LM):
        """Answers every request with a dummy value; lm-eval logs the exact requests in its samples."""
        def loglikelihood(self, requests, disable_tqdm: bool = False):
            return [(-1.0, False) for _ in requests]

        def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
            return [-1.0 for _ in requests]

        def generate_until(self, requests, disable_tqdm: bool = False):
            return ["" for _ in requests]
    return Recorder()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], dest="overrides")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    run = start_run(cfg, run_id=args.run_id, argv=sys.argv)
    log = get_logger("p5_export", run.path("run.log"))

    from lm_eval import simple_evaluate
    from lm_eval.tasks import TaskManager
    from lm_eval.utils import hash_string
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    pool = pd.read_parquet(REPO / cfg["pool_path"])
    ref = pd.read_parquet(REPO / cfg["hash_reference"] / "outcomes.parquet")
    ref_hash = dict(zip(ref["query_id"], ref["prompt_hash"]))
    sel_cfg = cfg["selection"]
    rng_seed = int(cfg["seed"])
    tm = TaskManager()
    rows, stats = [], {}
    for task in cfg["tasks"]:
        spec = DEFAULT_SPECS[task]
        if spec.kind != MC:
            raise ValueError(f"{task} is not multiple-choice")
        sel = pool[(pool["task"] == task) & (pool["split"] == sel_cfg["split"])]
        if sel_cfg.get("per_task"):
            sel = sel.sample(min(int(sel_cfg["per_task"]), len(sel)), random_state=rng_seed)
        samples, by_doc = {}, defaultdict(dict)
        for lm_task, grp in sel.groupby("lm_task"):
            samples[lm_task] = sorted(int(i) for i in grp["doc_index"])
            for r in grp.to_dict("records"):
                by_doc[lm_task][int(r["doc_index"])] = r
        res = simple_evaluate(model=make_recorder(), tasks=sorted(samples), num_fewshot=spec.num_fewshot,
                              samples=samples, log_samples=True, bootstrap_iters=0, task_manager=tm,
                              random_seed=rng_seed, numpy_random_seed=rng_seed, torch_random_seed=rng_seed,
                              fewshot_random_seed=rng_seed)
        n_bad_hash = 0
        for lm_task in sorted(samples):
            for s in res["samples"][lm_task]:
                r = by_doc[lm_task][int(s["doc_id"])]
                if s["doc_hash"] != r["lm_doc_hash"]:
                    raise RuntimeError(f"{r['query_id']}: doc hash mismatch")
                pairs = [a for a in s["arguments"]]       # (context, continuation) per option
                # Winogrande (partial scoring) has one context per option; the other tasks share one context
                if hash_string(pairs[0][0]) != s["prompt_hash"] or ref_hash.get(r["query_id"]) not in (None, s["prompt_hash"]):
                    n_bad_hash += 1
                enc = [encode_pair(tok, p[0], p[1]) for p in pairs]
                rows.append({"id": r["query_id"], "task": task, "metric": r["metric"], "gold": int(r["gold"]),
                             "lm_choices": [p[1] for p in pairs], "ctxs": [e[0] for e in enc], "conts": [e[1] for e in enc],
                             "prompt_hash": s["prompt_hash"], "in_reference": r["query_id"] in ref_hash})
        lens = [len(x["ctxs"][0]) for x in rows if x["task"] == task]
        stats[task] = {"n": len(lens), "bad_prompt_hash": n_bad_hash, "ctx_tokens_median": float(np.median(lens)),
                       "ctx_tokens_max": int(max(lens))}
        log.info("[%s] %d questions, prompt-hash mismatches %d, ctx tokens median %.0f max %d", task, len(lens),
                 n_bad_hash, stats[task]["ctx_tokens_median"], stats[task]["ctx_tokens_max"])
    bad = sum(v["bad_prompt_hash"] for v in stats.values())
    models = Path(cfg["models_dir"]) if Path(cfg["models_dir"]).is_absolute() else REPO / cfg["models_dir"]
    models.mkdir(parents=True, exist_ok=True)
    out = models / f"{cfg['name']}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")
    run.write_json("export.json", {"file": str(out), "n": len(rows), "bad_prompt_hash": bad, "per_task": stats,
                                   "hash_reference": cfg["hash_reference"]})
    log.info("wrote %d questions to %s (prompt-hash mismatches: %d)", len(rows), out, bad)
    close_logger(log)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
