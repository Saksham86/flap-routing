"""P3b (CPU): pre-registered router re-run (notes/p3b_preregistration.md).

Differences from scripts/p3_routers.py (run 1, kept unchanged):
  * populations: multiple-choice questions (primary) and all questions with the generation guard (queries without
    answer options always go to v0); fixed-variant baselines and the hull get the same guard;
  * paired estimators of the downgrade loss d_k = s_0 - s_k from soft gold-option probabilities
    (src/qacr/router/paired.py): paired_task_id (task-oracle reference), paired_prior (task inferred from text),
    paired_hier (primary: prior + ridge residual), paired_knn, and paired_hier_hard (hard-target ablation);
  * feature sets chosen on val: MiniLM, the served LLM's own token-embedding mean (PCA on train), or both;
  * router overhead measured on THIS machine, batch 1, per router and feature set;
  * cost models: laptop CPU (primary, measured by scripts/p1_cpu_session.py), T4, parameter ratio (reference);
  * success criteria S1-S3 evaluated on test for the primary cost model and written to criteria.json.
Every choice (features, hyper-parameters, lambda) is made on val; test is only replayed.

Outputs in results/p3/<run_id>/: summary.csv, criteria.json, results_<cost_model>.json, curves_<cost_model>.csv,
  selection.json, model_selection.json, overhead_ms.json, encoders.json, splits_accuracy.csv

Usage: python scripts/p3b_routers.py --config configs/p3b_routers.yaml
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from p3_routers import clean, embed_all, fit_candidates, load_long, measure_overhead, param_ratio_profiles  # noqa: E402
from qacr.common.config import get_dotted, load_config  # noqa: E402
from qacr.common.logging_utils import close_logger, get_logger  # noqa: E402
from qacr.common.run import start_run  # noqa: E402
from qacr.common.seed import seed_everything  # noqa: E402
from qacr.eval.headroom import analyze, hull_accuracy, load_profiles, query_costs, upper_hull  # noqa: E402
from qacr.router.estimators import KNN, MLP, ExternalDifficulty, LogReg, Platt, RuleTable, TaskTable  # noqa: E402
from qacr.router.features import Features, PCAProjector, concat_unit, handcrafted, make_encoder, query_text  # noqa: E402
from qacr.router.paired import PairedHier, PairedKNN, PairedPrior, mse, paired_targets, scores, soft_targets  # noqa: E402
from qacr.router.policy import (TARGETS, area_above_hull, bootstrap, bootstrap_compare, curve, guarded, mcnemar,  # noqa: E402
                                replay, route, select, static_points)

POPULATIONS = ("mc", "all_guarded")
NO_FEATURES = {"task_table", "paired_task_id"}       # read request metadata only


def matrix(long: pd.DataFrame, ids: np.ndarray, variants: list[str], col: str, allow_nan: bool = False) -> np.ndarray:
    w = long[long["query_id"].isin(set(ids))].pivot(index="query_id", columns="variant", values=col)
    out = w.loc[ids, variants].to_numpy(dtype=float, na_value=np.nan)
    if not allow_nan and np.isnan(out).any():
        raise ValueError(f"outcome matrix incomplete for '{col}'")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], dest="overrides")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    seed = int(cfg["seed"])
    seed_everything(seed)
    run = start_run(cfg, run_id=args.run_id, argv=sys.argv)
    log = get_logger("p3b.routers", run.path("run.log"))

    pool = pd.read_parquet(REPO / get_dotted(cfg, "pool.path", "data/p2/query_pool.parquet")).sort_values("query_id")
    evaluate_test = bool(cfg.get("evaluate_test", True))
    variants = list(cfg["outcomes"]["trainval"].keys())
    if evaluate_test and list(cfg["outcomes"]["test"].keys()) != variants:
        raise ValueError("outcomes.trainval and outcomes.test must list the same variants in the same order")
    long_tv = load_long(cfg["outcomes"]["trainval"], pool, ["train", "val"])
    long_te = load_long(cfg["outcomes"]["test"], pool, ["test"]) if evaluate_test else None
    splits = ["train", "val", "test"] if evaluate_test else ["train", "val"]
    used = pool[pool["split"].isin(splits)]
    ids, texts = used["query_id"].to_numpy(), query_text(used)
    n_choices = used["n_choices"].to_numpy()
    split_of, task_all = used["split"].to_numpy(), used["task"].astype(str).to_numpy()
    rows = {s: np.flatnonzero(split_of == s) for s in splits}
    log.info("variants %s; queries %s", variants, {s: len(r) for s, r in rows.items()})

    # --- features -----------------------------------------------------------------------------------------------
    cache_dir = cfg.get("embedding_cache_dir")
    encoders, emb, projectors, enc_meta = {}, {}, {}, {}
    for name, spec in cfg["encoders"].items():
        encoders[name] = make_encoder(spec)
        cache = Path(cache_dir) / f"{name}.npz" if cache_dir else None
        E = embed_all(encoders[name], ids, texts, cache, log).astype(np.float32)
        if spec.get("pca"):
            projectors[name] = PCAProjector(int(spec["pca"]), seed).fit(E[rows["train"]])
            E = projectors[name].transform(E)
        emb[name] = E
        enc_meta[name] = {"name": encoders[name].name, "commit": encoders[name].commit, "dim": int(E.shape[1]), "pca": spec.get("pca")}
    run.write_json("encoders.json", enc_meta)
    hand = handcrafted(texts, n_choices)
    fsets = {fs: (emb[m[0]] if len(m) == 1 else concat_unit(*[emb[x] for x in m])) for fs, m in cfg["feature_sets"].items()}

    # --- outcome matrices ---------------------------------------------------------------------------------------
    long_of = {"train": long_tv, "val": long_tv, "test": long_te}
    qid = {s: ids[rows[s]] for s in splits}
    Y = {s: matrix(long_of[s], qid[s], variants, "correct") for s in splits}
    S = {s: matrix(long_of[s], qid[s], variants, "soft", allow_nan=True) for s in splits}
    mc = {s: n_choices[rows[s]] > 0 for s in splits}
    for s in splits:
        if np.isnan(S[s][mc[s]]).any():
            raise ValueError(f"{s}: multiple-choice queries without a soft score")
    acc_tab = pd.DataFrame({f"{s}_{p}": dict(zip(variants, (Y[s][mc[s]] if p == "mc" else Y[s]).mean(axis=0)))
                            for s in splits for p in ("mc", "all")})
    acc_tab.to_csv(run.path("splits_accuracy.csv"))
    log.info("accuracy per split:\n%s", acc_tab.round(4).to_string())

    def feats(fs: str, s: str) -> Features:
        r = rows[s][mc[s]]
        return Features(fsets[fs][r], hand[r], task_all[r])

    Ds = {s: paired_targets(soft_targets(Y[s], S[s]))[mc[s]] for s in splits}
    Dh = {s: paired_targets(Y[s])[mc[s]] for s in splits}
    Ymc = {s: Y[s][mc[s]] for s in splits}

    # --- paired estimators: fit on MC train, choose on MC val (MSE of the soft downgrade loss) ---------------------
    pc = cfg.get("paired", {})
    pa, tc = float(pc.get("prior_alpha", 1.0)), float(pc.get("task_C", 1.0))
    sel_log: dict = {"val_mse": {}}
    fitted: dict[str, tuple] = {}                         # name -> (kind, [estimators], feature set)

    def best_of(name: str, cands: list[tuple[str, dict, object]]):
        scored = []
        for fs, hp, est in cands:
            m = mse(est.predict(feats(fs, "val")), Ds["val"])
            sel_log["val_mse"].setdefault(name, []).append({"feature_set": fs, **hp, "mse": m})
            scored.append((m, fs, hp, est))
        m, fs, hp, est = min(scored, key=lambda x: x[0])
        sel_log[name] = {"feature_set": fs, **hp, "val_mse": m}
        log.info("%s: chose %s %s (val MSE %.5f)", name, fs, hp, m)
        return est, fs, hp

    any_fs = next(iter(fsets))
    est = PairedPrior(use_task_id=True, alpha=pa).fit(feats(any_fs, "train"), Ds["train"])
    sel_log["paired_task_id"] = {"val_mse": mse(est.predict(feats(any_fs, "val")), Ds["val"])}
    fitted["paired_task_id"] = ("paired", [est], any_fs)
    est, fs, _ = best_of("paired_prior", [(fs, {}, PairedPrior(False, pa, tc, seed).fit(feats(fs, "train"), Ds["train"])) for fs in fsets])
    fitted["paired_prior"] = ("paired", [est], fs)
    sel_log["task_classifier_val_accuracy"] = est.task_accuracy(feats(fs, "val"))
    log.info("task classifier (no task id at inference): val accuracy %.4f", sel_log["task_classifier_val_accuracy"])
    alphas = pc.get("ridge_alpha", [1.0, 10.0, 100.0, 1000.0, 10000.0, None])
    est, fs, hp = best_of("paired_hier", [(fs, {"ridge_alpha": a}, PairedHier(a, pa, tc, seed).fit(feats(fs, "train"), Ds["train"]))
                                          for fs in fsets for a in alphas])
    fitted["paired_hier"] = ("paired", [est], fs)
    fitted["paired_hier_hard"] = ("paired", [PairedHier(hp["ridge_alpha"], pa, tc, seed).fit(feats(fs, "train"), Dh["train"])], fs)
    est, fs, _ = best_of("paired_knn", [(fs, {"k": k}, PairedKNN(int(k), float(pc.get("knn_shrink", 10.0)), tc, seed).fit(feats(fs, "train"), Ds["train"]))
                                        for fs in fsets for k in pc.get("knn_k", [20, 50, 100, 200])])
    fitted["paired_knn"] = ("paired", [est], fs)

    # --- run-1 per-variant estimators, refitted on the MC population (unchanged estimators and grids) -------------
    r1 = cfg.get("run1_routers", {})
    fs1 = r1.get("feature_set", "minilm")
    f_tr, f_val = feats(fs1, "train"), feats(fs1, "val")
    seeds = list(r1.get("mlp_seeds", [0, 1, 2, 3, 4]))
    fitted["task_table"] = ("per_variant", [TaskTable().fit(f_tr, Ymc["train"])], fs1)
    fitted["rule_table"] = ("per_variant", [RuleTable().fit(f_tr, Ymc["train"])], fs1)
    est, h, _ = fit_candidates(lambda C: LogReg(C=C), r1.get("logreg_C", [0.01, 0.1, 1.0]), f_tr, Ymc["train"], f_val, Ymc["val"])
    fitted["logreg"], sel_log["logreg_C"] = ("per_variant", [est], fs1), h
    est, h, _ = fit_candidates(lambda k: KNN(k=k), r1.get("knn_k", [10, 20, 50, 100]), f_tr, Ymc["train"], f_val, Ymc["val"])
    fitted["knn"], sel_log["knn_k"] = ("per_variant", [est], fs1), h
    _, h, _ = fit_candidates(lambda a: MLP(hidden=int(r1.get("mlp_hidden", 128)), alpha=a, seed=seeds[0]), r1.get("mlp_alpha", [1e-3, 1e-1]),
                             f_tr, Ymc["train"], f_val, Ymc["val"])
    sel_log["mlp_alpha"] = h
    fitted["mlp"] = ("per_variant", [MLP(hidden=int(r1.get("mlp_hidden", 128)), alpha=h, seed=s).fit(f_tr, Ymc["train"]) for s in seeds], fs1)
    rb_path = get_dotted(cfg, "routerbench_labels", "data/p2/routerbench_labels.parquet")
    rb = pd.read_parquet(REPO / rb_path if not Path(rb_path).is_absolute() else rb_path).set_index("query_id")
    d_train = rb["rb_mean_score"].reindex(qid["train"][mc["train"]]).to_numpy(dtype=float)
    if (~np.isnan(d_train)).sum() >= 2:
        fitted["external_difficulty"] = ("per_variant", [ExternalDifficulty().fit(f_tr, Ymc["train"], d_train)], fs1)
    run.write_json("model_selection.json", clean(sel_log))

    # --- router scores on val/test MC queries ------------------------------------------------------------------
    eval_splits = [s for s in splits if s != "train"]
    P: dict[str, list[dict[str, np.ndarray]]] = {}
    for name, (kind, ests, fs) in fitted.items():
        P[name] = []
        for est in ests:
            if kind == "paired":
                P[name].append({s: scores(est.predict(feats(fs, s))) for s in eval_splits})
            else:
                platt = Platt().fit(est.predict(feats(fs, "val")), Ymc["val"]) if r1.get("platt", True) else None
                P[name].append({s: (platt.predict(est.predict(feats(fs, s))) if platt else est.predict(feats(fs, s))) for s in eval_splits})

    # --- router overhead on THIS machine, one query at a time --------------------------------------------------
    probe_i = int(rows["val"][mc["val"]][0])
    probe_text, probe_n = [texts[probe_i]], n_choices[probe_i:probe_i + 1]

    def probe_features(fs: str) -> Features:
        parts = []
        for m in cfg["feature_sets"][fs]:
            e = encoders[m].encode(probe_text, device="cpu").astype(np.float32)
            parts.append(projectors[m].transform(e) if m in projectors else e)
        e = parts[0] if len(parts) == 1 else concat_unit(*parts)
        return Features(e, handcrafted(probe_text, probe_n), task_all[probe_i:probe_i + 1])

    overhead = {}
    for name, (kind, ests, fs) in fitted.items():
        if name in NO_FEATURES:
            overhead[name] = 0.0
        elif name == "rule_table":
            overhead[name] = measure_overhead(lambda: ests[0].predict(Features(fsets[fs][probe_i:probe_i + 1], handcrafted(probe_text, probe_n),
                                                                               task_all[probe_i:probe_i + 1])))
        else:
            overhead[name] = measure_overhead(lambda e=ests[0], f=fs: e.predict(probe_features(f)))
    run.write_json("overhead_ms.json", {"machine": __import__("platform").processor(), "ms_per_query": overhead})
    log.info("router overhead (ms per query, this CPU, batch 1): %s", {k: round(v, 2) for k, v in overhead.items()})

    # --- cost models -------------------------------------------------------------------------------------------
    names = cfg["variant_profile_names"]
    cost_models = {}
    for label, spec in cfg["profiles"].items():
        if not spec or not spec.get("dir"):
            log.warning("cost model %s: no profile directory yet (skipped)", label)
            continue
        cost_models[label] = load_profiles(spec, names)
    if get_dotted(cfg, "param_ratio.base") in cost_models:
        cost_models["param_ratio"] = param_ratio_profiles(cost_models[cfg["param_ratio"]["base"]], cfg["outcomes"]["trainval"], variants)
    lo, hi, n = get_dotted(cfg, "lambda_grid", [-3, 1, 81])
    lambdas = [0.0] + [float(x) for x in np.logspace(lo, hi, int(n))]
    primary_cm, primary_router = cfg.get("primary_cost_model", "CPU_laptop"), cfg.get("primary_router", "paired_hier")
    comparisons = {"S2": (primary_router, "paired_prior"), "S3": ("paired_prior", "paired_task_id"),
                   "primary_vs_run1_task_table": (primary_router, "task_table")}
    n_boot = int(cfg.get("bootstrap", 10000))

    selection, summary, criteria_inputs = {}, [], {}
    for label, prof in cost_models.items():
        C = {}
        for s in splits:
            sel = long_of[s][long_of[s]["query_id"].isin(set(qid[s]))].copy()
            sel["cost_ms"] = query_costs(sel, prof)
            C[s] = sel.pivot(index="query_id", columns="variant", values="cost_ms").loc[qid[s], variants].to_numpy(dtype=float)
        res, curves = {"cost_model": label, "variants": variants, "populations": {}}, []
        for pop in POPULATIONS:
            def pop_mats(s):
                if pop == "mc":
                    return Y[s][mc[s]], C[s][mc[s]], task_all[rows[s]][mc[s]], np.ones(int(mc[s].sum()), bool)
                return guarded(Y[s], ~mc[s]), guarded(C[s], ~mc[s]), task_all[rows[s]], mc[s]
            M = {s: pop_mats(s) for s in splits}
            unit = float(M["train"][1][:, 0].mean())
            Ct = {s: M[s][1] / unit for s in splits}             # MC cost depends only on the known prompt length
            ref_val = float(M["val"][0][:, 0].mean())
            pres = {"static_val": {v: {"accuracy": a, "cost_ms": c} for c, a, v in static_points(M["val"][0], M["val"][1], variants)},
                    "routers": {}}
            if evaluate_test:
                Yt, Ctest, tt, _ = M["test"]
                pts = static_points(Yt, Ctest, variants)
                hull = upper_hull(pts)
                pres["static_test"] = {v: {"accuracy": a, "cost_ms": c, "macro_accuracy": float(pd.Series(Yt[:, j]).groupby(tt).mean().mean())}
                                       for j, (c, a, v) in enumerate(pts)}
                pres["hull_test"] = [{"variant": v, "cost_ms": c, "accuracy": a} for c, a, v in hull]
                if pop == "mc":
                    te = long_te[long_te["query_id"].isin(set(qid["test"][mc["test"]]))].copy()
                    te["cost_ms"] = query_costs(te, prof)
                    pres["oracle_test"] = {k: v for k, v in analyze(te, order=variants).items()
                                           if k in ("oracle", "informative_oracle", "hull_accuracy_at_oracle_cost", "headroom_points")}

            def full_scores(ps: dict, s: str) -> np.ndarray:
                if pop == "mc":
                    return ps[s]
                out = np.zeros((len(rows[s]), len(variants)))
                out[mc[s]] = ps[s]
                return out

            picks0 = {}
            for name in P:
                over = overhead[name] * (1.0 if pop == "mc" else float(mc["test" if evaluate_test else "val"].mean()))
                per_seed = []
                for i, ps in enumerate(P[name]):
                    sv = full_scores(ps, "val")
                    cv = curve(sv, Ct["val"], lambdas, M["val"][0], M["val"][1], M["val"][2], over)
                    curves.append(cv.assign(router=name, seed=i, split="val", population=pop))
                    lam = {t: select(cv, t, ref_val) for t in TARGETS}
                    selection.setdefault(label, {}).setdefault(pop, {}).setdefault(name, []).append(lam)
                    sr = {"lambda": lam}
                    if evaluate_test:
                        st = full_scores(ps, "test")
                        ct = curve(st, Ct["test"], lambdas, Yt, Ctest, tt, over)
                        curves.append(ct.assign(router=name, seed=i, split="test", population=pop))
                        a = area_above_hull(ct, hull)
                        sr["area_above_hull_points"] = None if a is None else 100 * a
                        for t, lm in lam.items():
                            if lm is None:
                                sr[t] = None
                                continue
                            pick = route(st, Ct["test"], lm)
                            rep = replay(pick, Yt, Ctest, tt, over)
                            yr = Yt[np.arange(len(pick)), pick]
                            sr[t] = {**rep, "gain_over_hull_points": 100 * (rep["accuracy"] - hull_accuracy(hull, rep["cost_ms"])),
                                     "saving_vs_unpruned": 1 - rep["cost_ms"] / float(Ctest[:, 0].mean()),
                                     "accuracy_vs_unpruned_points": 100 * (rep["accuracy"] - float(Yt[:, 0].mean())),
                                     "mcnemar_vs_unpruned": mcnemar(yr, Yt[:, 0])}
                            if i == 0:
                                picks0[(name, t)] = (pick, over)
                                if t != "best_accuracy":
                                    sr[t]["bootstrap"] = bootstrap(pick, Yt, Ctest, over, variants, n_boot, seed)
                    per_seed.append(sr)
                pres["routers"][name] = {"overhead_ms": over, "seeds": per_seed}
                if evaluate_test:
                    for t in TARGETS:
                        ok = [s[t] for s in per_seed if s.get(t)]
                        row = {"cost_model": label, "population": pop, "router": name, "target": t, "reachable_on_val": bool(ok)}
                        if ok:
                            b = ok[0].get("bootstrap", {})
                            gains = [s["gain_over_hull_points"] for s in ok]
                            row.update({"n_seeds": len(ok), "accuracy": float(np.mean([s["accuracy"] for s in ok])),
                                        "accuracy_std": float(np.std([s["accuracy"] for s in ok])),
                                        "macro_accuracy": float(np.mean([s["macro_accuracy"] for s in ok])),
                                        "cost_ms": float(np.mean([s["cost_ms"] for s in ok])),
                                        "saving_vs_unpruned": float(np.mean([s["saving_vs_unpruned"] for s in ok])),
                                        "accuracy_vs_unpruned_points": float(np.mean([s["accuracy_vs_unpruned_points"] for s in ok])),
                                        "gain_over_hull_points": float(np.nanmean(gains)) if not all(math.isnan(g) for g in gains) else float("nan"),
                                        "saving_ci95": b.get("cost_saving_vs_unpruned_ci95"), "gain_over_hull_ci95": b.get("gain_over_hull_ci95")})
                        summary.append(row)
            if evaluate_test:
                pres["comparisons"] = {}
                for cname, (a, b) in comparisons.items():
                    for t in ("iso_1pt", "iso_95pct"):
                        if (a, t) in picks0 and (b, t) in picks0:
                            (pa_, oa), (pb_, ob) = picks0[(a, t)], picks0[(b, t)]
                            pres["comparisons"][f"{cname}:{t}"] = {"a": a, "b": b, **bootstrap_compare(pa_, oa, pb_, ob, Yt, Ctest, variants, n_boot, seed)}
                criteria_inputs[(label, pop)] = pres
            res["populations"][pop] = pres
        pd.concat(curves, ignore_index=True).to_csv(run.path(f"curves_{label}.csv"), index=False)
        run.write_json(f"results_{label}.json", clean(res))
        log.info("[%s] routers replayed", label)

    run.write_json("selection.json", clean(selection))
    if evaluate_test:
        run.write_json("criteria.json", clean(criteria(criteria_inputs, primary_cm, primary_router)))
        if summary:
            tab = pd.DataFrame(summary)
            tab.to_csv(run.path("summary.csv"), index=False)
            show = tab[(tab.target == "iso_1pt")][["cost_model", "population", "router", "accuracy", "cost_ms", "saving_vs_unpruned",
                                                   "accuracy_vs_unpruned_points", "gain_over_hull_points"]]
            log.info("test split, iso_1pt:\n%s", show.round(4).to_string())
    close_logger(log)
    return 0


def _verdict(ci) -> str | None:
    if not ci or ci[0] is None:
        return None
    return "above_0" if ci[0] > 0 else ("below_0" if ci[1] < 0 else "contains_0")


def criteria(inputs: dict, primary_cm: str, primary_router: str, target: str = "iso_1pt") -> dict:
    """S1-S3 of notes/p3b_preregistration.md, on (primary cost model, MC population, iso_1pt)."""
    pres = inputs.get((primary_cm, "mc"))
    if pres is None:
        return {"status": "pending", "reason": f"cost model {primary_cm} not available in this run"}
    seed0 = pres["routers"][primary_router]["seeds"][0].get(target)
    out = {"status": "evaluated", "cost_model": primary_cm, "population": "mc", "target": target, "router": primary_router}
    if seed0 is None:
        out["S1"] = {"met": False, "reason": "target not reachable on val"}
    else:
        b = seed0["bootstrap"]
        s_ci, g_ci = b["cost_saving_vs_unpruned_ci95"], b["gain_over_hull_ci95"]
        out["S1"] = {"met": bool(s_ci and s_ci[0] > 0 and g_ci and g_ci[0] > 0 and seed0["accuracy_vs_unpruned_points"] >= -1.0),
                     "saving_vs_unpruned": seed0["saving_vs_unpruned"], "saving_ci95": s_ci,
                     "accuracy_vs_unpruned_points": seed0["accuracy_vs_unpruned_points"],
                     "gain_over_hull_points": seed0["gain_over_hull_points"], "gain_over_hull_ci95": g_ci}
    for key in ("S2", "S3"):
        c = pres.get("comparisons", {}).get(f"{key}:{target}")
        out[key] = {"comparison": None if c is None else f"{c['a']} - {c['b']}",
                    "gain_difference_ci95": None if c is None else c["gain_over_hull_a_minus_b_ci95"],
                    "verdict": None if c is None else _verdict(c["gain_over_hull_a_minus_b_ci95"])}
    return out


if __name__ == "__main__":
    raise SystemExit(main())
