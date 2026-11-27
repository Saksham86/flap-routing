"""P4 (CPU, laptop): numerical verification of the nested llama.cpp runtime against the HF model.

For a fixed set of token sequences (real multiple-choice contexts from the pool's val split + random tokens):
  * reference: HF model in fp32 with each pruning plan applied (original, unpermuted weights; qacr.pruning.flap)
  * candidates (logits of every position, from qacr-bench --mode logits):
      nested_<type>   one nested GGUF, every variant selected at run time       (deployment mode A)
      pruned_<type>   stand-alone pruned GGUF per variant (deci arch)           (deployment modes B/C)
Checks (written to verify.json; the run fails if a required check fails):
  1. nested == pruned, bit for bit, for every variant and type (the nested runtime computes exactly the pruned model)
  2. nested_f16 vs HF fp32: top-1 agreement >= min_top1_f16 and mean KL <= max_kl_f16 for every variant
     (the GGUF + patch implement the plans: permutation, slicing, biases)
  3. nested_q8_0 vs HF fp32: reported, not gated (the effect of 8-bit weights; the live check on the Nano measures
     its effect on answers)

Usage: python scripts/p4_verify_gguf.py --config configs/p4_verify_gguf.yaml
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from qacr.common.config import load_config  # noqa: E402
from qacr.common.logging_utils import close_logger, get_logger  # noqa: E402
from qacr.common.run import start_run  # noqa: E402


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def compare(ref: np.ndarray, got: np.ndarray, later: np.ndarray) -> dict:
    """``later``: mask of positions > 0 (position 0 has no context: no answer is ever scored there, and 8-bit
    activations of the first token are far off; it is reported separately)."""
    lr, lg = log_softmax(ref.astype(np.float64)), log_softmax(got.astype(np.float64))
    kl = (np.exp(lr) * (lr - lg)).sum(-1)
    top = ref.argmax(-1) == got.argmax(-1)
    return {"max_abs_logit_diff": float(np.abs(ref - got).max()), "top1_agreement": float(top[later].mean()),
            "kl_mean": float(kl[later].mean()), "kl_median": float(np.median(kl[later])), "kl_max": float(kl[later].max()),
            "first_position": {"kl_mean": float(kl[~later].mean()), "top1_agreement": float(top[~later].mean())}}


def run_logits(bench: str, model: Path, variants: list[int], seq_file: Path, out: Path, threads: int, env: dict) -> np.ndarray:
    cmd = [bench, "--mode", "logits", "-m", str(model), "--variants", ",".join(map(str, variants)),
           "--queries", str(seq_file), "--out", str(out), "--threads", str(threads)]
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"qacr-bench failed ({res.returncode}): {res.stderr[-2000:]}")
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    n_vocab = next(x["n_vocab"] for x in lines if x["kind"] == "meta")
    n_pos = sum(x["n"] for x in lines if x["kind"] == "logits")
    return np.fromfile(str(out) + ".f32", dtype=np.float32).reshape(n_pos, n_vocab)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], dest="overrides")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    run = start_run(cfg, run_id=args.run_id, argv=sys.argv)
    log = get_logger("p4_verify", run.path("run.log"))

    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from qacr.pruning.flap import PrunePlan, apply_plan

    base_id = cfg["base"]["path"]
    tok = AutoTokenizer.from_pretrained(base_id)
    pool = pd.read_parquet(REPO / cfg["pool_path"])
    rng = np.random.default_rng(cfg["seed"])
    val = pool[pool["split"] == "val"]
    picks = val.groupby("task", group_keys=False).apply(lambda d: d.sample(cfg["questions_per_task"], random_state=cfg["seed"]))
    text_col = cfg.get("text_column", "query_text")
    seqs = [tok(t, add_special_tokens=False)["input_ids"][: cfg["max_len"]] for t in picks[text_col]]
    seqs += [rng.integers(100, tok.vocab_size, size=n).tolist() for n in cfg["random_lengths"]]
    seq_file = run.path("sequences.txt")
    seq_file.write_text("\n".join(" ".join(map(str, s)) for s in seqs) + "\n")
    log.info("%d sequences, %d positions", len(seqs), sum(map(len, seqs)))
    later = np.ones(sum(map(len, seqs)), dtype=bool)
    later[np.cumsum([0] + [len(x) for x in seqs[:-1]])] = False

    ladder = REPO / cfg["ladder_run"]
    names = ["full"] + list(cfg["variants"])
    plans = [None] + [PrunePlan.load(ladder / "plans" / f"{v}.safetensors") for v in cfg["variants"]]
    base = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float32).eval()
    ref = {}
    with torch.no_grad():
        for name, plan in zip(names, plans):
            m = base if plan is None else apply_plan(copy.deepcopy(base), plan, physical=True)
            ref[name] = np.concatenate([m(torch.tensor([s])).logits[0].numpy() for s in seqs])
            log.info("HF reference %s done", name)
            if plan is not None:
                del m

    env = {**os.environ, "LLAMA_GRAPH_REUSE_DISABLE": "1"}
    if cfg.get("extra_path"):
        env["PATH"] = os.pathsep.join(str(REPO / p) for p in cfg["extra_path"]) + os.pathsep + env["PATH"]
    models = REPO / cfg["models_dir"]
    bench = cfg["bench"] if Path(cfg["bench"]).is_absolute() else str(REPO / cfg["bench"])
    stem = cfg.get("stem", "smollm2-1.7b")
    report, ok = {"sequences": len(seqs), "positions": int(sum(map(len, seqs))), "checks": {}}, True
    nano_ref = {"qtype": "q8_0", "argmax": {}}
    for t in cfg["types"]:
        nested = run_logits(bench, models / f"{stem}-nested-{t}.gguf", list(range(len(names))), seq_file,
                            run.path(f"nested_{t}.jsonl"), cfg["threads"], env)
        n_pos = nested.shape[0] // len(names)
        for k, name in enumerate(names):
            got = nested[k * n_pos:(k + 1) * n_pos]
            if t == "q8_0":
                nano_ref["argmax"][name] = got.argmax(-1).tolist()
            fname = f"{stem}-perm-{t}.gguf" if k == 0 else f"{stem}-{name}-{t}.gguf"
            pruned = run_logits(bench, models / fname, [0], seq_file, run.path(f"pruned_{name}_{t}.jsonl"), cfg["threads"], env)
            same = bool(np.array_equal(got, pruned))
            vs_hf = compare(ref[name], got, later)
            entry = {"nested_equals_pruned_bitwise": same, "nested_vs_hf_fp32": vs_hf}
            ok &= same
            if t == "f16":
                gate = vs_hf["top1_agreement"] >= cfg["min_top1_f16"] and vs_hf["kl_mean"] <= cfg["max_kl_f16"]
                entry["f16_gate_passed"] = bool(gate)
                ok &= gate
            report["checks"][f"{t}/{name}"] = entry
            log.info("%s/%s: nested==pruned %s, vs HF: top1 %.4f, KL mean %.2e, max|dlogit| %.3f", t, name, same,
                     vs_hf["top1_agreement"], vs_hf["kl_mean"], vs_hf["max_abs_logit_diff"])
            for f in run.dir.glob("*.f32"):
                f.unlink()
    report["passed"] = bool(ok)
    # reference for the on-device verify step (scripts/p5_nano_session.py): same sequences, laptop Q8_0 top-1
    import shutil
    shutil.copy2(seq_file, models / "verify_sequences.txt")
    (models / "verify_reference_q8_0.json").write_text(json.dumps(nano_ref))
    run.write_json("verify.json", report)
    log.info("verification %s: %s", "PASSED" if ok else "FAILED", run.dir)
    close_logger(log)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
