"""P5: multiple-choice outcomes from llama.cpp (Q8_0, nested runtime) in the P2 outcome schema, and their agreement
with the HF outcome runs.

Two uses:
  * laptop (default): score every exported question (scripts/p5_export_queries.py) on every variant of the nested
    GGUF, one fresh qacr-bench process per variant -> outcomes_<variant>.parquet: the deployment-faithful outcome
    matrix (the weights the Nano runs, 8-bit) next to the HF fp16 one.
  * Nano live check (--live <nano session run dir>): parse its live.jsonl the same way.
In both cases, per variant and task: accuracy (llama.cpp vs HF), answer agreement, flipped answers, and the
log-likelihood difference, written to agreement.json. Correctness uses the same rule as P2 (qacr.data.outcomes.mc_scores
with the task's primary metric).

Usage: python scripts/p5_score_llamacpp.py --config configs/p5_score_llamacpp.yaml [--live results/p5/<nano_run>]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qacr.common.config import load_config  # noqa: E402
from qacr.common.logging_utils import close_logger, get_logger  # noqa: E402
from qacr.common.run import start_run  # noqa: E402
from qacr.data.outcomes import mc_scores  # noqa: E402


def to_outcomes(raw: list[dict], questions: dict[str, dict], names: list[str]) -> pd.DataFrame:
    rows = []
    for r in raw:
        if "loglik" not in r:
            continue
        q = questions[r["id"]]
        lls = [float(x[0]) for x in r["loglik"]]
        sc = mc_scores(lls, q["lm_choices"], int(q["gold"]))
        m = q["metric"]
        rows.append({"query_id": r["id"], "variant": names[int(r["variant"])], "task": q["task"],
                     "correct": int(sc[m]), "acc": sc["acc"], "acc_norm": sc["acc_norm"], "soft": sc[f"soft_{m}"],
                     "pred": sc["pred_norm" if m == "acc_norm" else "pred"], "gold": int(q["gold"]), "lls": lls,
                     "n_ctx_tokens": int(r["n_ctx"]), "prefill_ms": float(r["prefill_ms"]),
                     "all_prefills_ms": float(r.get("all_prefills_ms", r["prefill_ms"])), "total_ms": float(r["total_ms"])})
    return pd.DataFrame(rows)


def agreement(ours: pd.DataFrame, ref: pd.DataFrame) -> dict:
    ref = ref[["query_id", "correct", "pred", "lls"]].rename(columns={"correct": "ref_correct", "pred": "ref_pred", "lls": "ref_lls"})
    m = ours.merge(ref, on="query_id", how="inner")
    if m.empty:
        return {"n": 0}
    m["ref_pred"] = m["ref_pred"].astype(int)
    m["ref_correct"] = m["ref_correct"].astype(int)
    dll = [float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)))) for a, b in zip(m["lls"], m["ref_lls"])]
    out = {"n": int(len(m)), "acc": float(m["correct"].mean()), "ref_acc": float(m["ref_correct"].mean()),
           "same_answer": float((m["pred"] == m["ref_pred"]).mean()),
           "same_correctness": float((m["correct"] == m["ref_correct"]).mean()),
           "flips_to_wrong": int(((m["ref_correct"] == 1) & (m["correct"] == 0)).sum()),
           "flips_to_right": int(((m["ref_correct"] == 0) & (m["correct"] == 1)).sum()),
           "max_abs_loglik_diff_median": float(np.median(dll))}
    out["per_task"] = {t: {"n": int(len(g)), "acc": float(g["correct"].mean()), "ref_acc": float(g["ref_correct"].mean()),
                           "same_answer": float((g["pred"] == g["ref_pred"]).mean())} for t, g in m.groupby("task")}
    return out


def load_ref(run_dir: Path) -> pd.DataFrame:
    df = pd.read_parquet(run_dir / "outcomes.parquet")
    df = df[df["lls"].notna()].copy()
    df["pred"] = pd.to_numeric(df["pred"])
    df["correct"] = pd.to_numeric(df["correct"])
    df["lls"] = [np.asarray(x, float) if not isinstance(x, str) else np.fromstring(x.strip("[]"), sep=" ") for x in df["lls"]]
    return df


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--live", default=None, help="Nano session run dir with live.jsonl (parse instead of scoring here)")
    ap.add_argument("--set", action="append", default=[], dest="overrides")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    if args.live:
        cfg["run_name"] = cfg["run_name"] + "_live"
    run = start_run(cfg, run_id=args.run_id, argv=sys.argv)
    log = get_logger("p5_score", run.path("run.log"))

    models = REPO / cfg["models_dir"]
    names = ["full"] + list(cfg["variants"])
    qfile = models / (cfg["live_queries_file"] if args.live else cfg["queries_file"])
    questions = {q["id"]: q for q in (json.loads(x) for x in qfile.read_text().splitlines() if x.strip())}
    raw: list[dict] = []
    if args.live:
        raw = [json.loads(x) for x in (Path(args.live) / "live.jsonl").read_text().splitlines() if x.strip()]
    else:
        bench = cfg["bench"] if Path(cfg["bench"]).is_absolute() else str(REPO / cfg["bench"])
        env = {**os.environ, "LLAMA_GRAPH_REUSE_DISABLE": "1"}
        if cfg.get("extra_path"):
            env["PATH"] = os.pathsep.join(str(REPO / p) for p in cfg["extra_path"]) + os.pathsep + env["PATH"]
        for k, name in enumerate(names):
            out = run.path(f"raw_{name}.jsonl")
            done = out.exists() and '"kind":"end","rc":0' in out.read_text()
            if not done:
                qk = run.path(f"queries_{name}.jsonl")
                qk.write_text("\n".join(json.dumps({"id": q["id"], "variant": k, "ctxs": q["ctxs"], "conts": q["conts"]})
                                        for q in questions.values()) + "\n")
                log.info("[%s] scoring %d questions", name, len(questions))
                res = subprocess.run([bench, "--mode", "score", "-m", str(models / cfg["nested_file"]), "--queries", str(qk),
                                      "--out", str(out), "--threads", str(cfg["threads"]), "--ctx", str(cfg["n_ctx"])],
                                     capture_output=True, text=True, env=env)
                if res.returncode != 0:
                    log.error("[%s] qacr-bench failed: %s", name, res.stderr[-2000:])
                    close_logger(log)
                    return 1
                qk.unlink()
            raw += [json.loads(x) for x in out.read_text().splitlines() if x.strip()]
    df = to_outcomes(raw, questions, names)
    report = {"source": "nano_live" if args.live else "laptop_llamacpp", "queries_file": str(qfile.name),
              "variants": {}}
    for name, g in df.groupby("variant"):
        g.to_parquet(run.path(f"outcomes_{name}.parquet"), index=False)
        entry = {"n": int(len(g)), "acc": float(g["correct"].mean()),
                 "acc_per_task": {t: float(x["correct"].mean()) for t, x in g.groupby("task")},
                 "prefill_ms_median": float(g["prefill_ms"].median())}
        ref_dir = (cfg.get("hf_outcomes") or {}).get(name)
        if ref_dir and (REPO / ref_dir / "outcomes.parquet").exists():
            entry["vs_hf"] = agreement(g, load_ref(REPO / ref_dir))
        lap = (cfg.get("laptop_llamacpp_run") or None)
        if args.live and lap and (REPO / lap / f"outcomes_{name}.parquet").exists():
            entry["vs_laptop_llamacpp"] = agreement(g, pd.read_parquet(REPO / lap / f"outcomes_{name}.parquet"))
        report["variants"][name] = entry
        log.info("[%s] n=%d acc %.4f%s", name, entry["n"], entry["acc"],
                 "" if "vs_hf" not in entry else f" | HF acc {entry['vs_hf']['ref_acc']:.4f}, same answer {entry['vs_hf']['same_answer']:.4f}")
    run.write_json("agreement.json", report)
    close_logger(log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
