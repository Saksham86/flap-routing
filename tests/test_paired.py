import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from qacr.router.features import Features, PCAProjector, concat_unit
from qacr.router.paired import PairedHier, PairedKNN, PairedPrior, mse, paired_targets, scores, soft_targets
from qacr.router.policy import bootstrap_compare, guarded, route

REPO = Path(__file__).resolve().parents[1]


def test_soft_and_paired_targets():
    Y = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
    S = np.array([[0.9, 0.4], [0.3, 0.6], [np.nan, np.nan]])
    s = soft_targets(Y, S)
    assert s.tolist() == [[0.9, 0.4], [0.3, 0.6], [1.0, 1.0]]
    d = paired_targets(s)
    assert d[:, 0].tolist() == [0, 0, 0] and d[:, 1] == pytest.approx([0.5, -0.3, 0.0])
    sc = scores(np.array([[0.2, 0.5]]))
    assert sc.tolist() == [[0.0, -0.5]]


def _world(n=2000, seed=0):
    """Two tasks; the cheap variant's loss depends on the task (prior) AND on a per-query signal (embedding dim 0)."""
    rng = np.random.default_rng(seed)
    task = np.array(["a", "b"])[rng.integers(0, 2, n)]
    emb = rng.normal(size=(n, 6))
    emb[:, 1] += np.where(task == "a", 3.0, -3.0)              # the task is readable from the text
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    hand = rng.normal(size=(n, 6))
    d = np.where(task == "a", 0.05, 0.25) + 0.2 * (emb[:, 0] > 0) + rng.normal(0, 0.05, n)
    D = np.column_stack([np.zeros(n), d])
    return Features(emb, hand, task), D


def test_prior_infers_the_task_from_text_and_matches_the_task_id_table():
    f, D = _world()
    fv, Dv = _world(seed=1)
    inferred = PairedPrior().fit(f, D)
    oracle = PairedPrior(use_task_id=True).fit(f, D)
    assert inferred.task_accuracy(fv) > 0.95
    assert mse(inferred.predict(fv), Dv) == pytest.approx(mse(oracle.predict(fv), Dv), rel=0.1)
    unseen = Features(fv.embedding[:3], fv.hand[:3], np.array(["zzz"] * 3))
    assert np.allclose(oracle.predict(unseen), oracle.global_)    # an unseen task id falls back to the global mean


def test_hier_residual_finds_the_per_query_signal_and_none_equals_the_prior():
    f, D = _world()
    fv, Dv = _world(seed=1)
    prior = PairedPrior().fit(f, D)
    hier = PairedHier(ridge_alpha=1.0).fit(f, D)
    assert mse(hier.predict(fv), Dv) < 0.6 * mse(prior.predict(fv), Dv)
    assert np.allclose(PairedHier(ridge_alpha=None).fit(f, D).predict(fv), prior.predict(fv))


def test_knn_beats_prior_and_shrinks_towards_it():
    f, D = _world()
    fv, Dv = _world(seed=1)
    prior = PairedPrior().fit(f, D).predict(fv)
    assert mse(PairedKNN(k=30).fit(f, D).predict(fv), Dv) < mse(prior, Dv)
    assert np.allclose(PairedKNN(k=5, shrink=1e9).fit(f, D).predict(fv), prior, atol=1e-6)


def test_paired_scores_route_down_only_where_the_loss_is_small():
    D_hat = np.array([[0, 0.01], [0, 0.4]])
    C = np.array([[1.0, 0.6], [1.0, 0.6]])
    assert route(scores(D_hat), C, 0.1).tolist() == [1, 0]


def test_guard_and_bootstrap_compare():
    Y = np.array([[1, 0], [0, 1], [1, 0]], dtype=float)
    g = guarded(Y, np.array([False, True, False]))
    assert g.tolist() == [[1, 0], [0, 0], [1, 0]]
    rng = np.random.default_rng(0)
    Y = rng.integers(0, 2, size=(300, 2)).astype(float)
    C = np.tile([10.0, 5.0], (300, 1))
    pick = rng.integers(0, 2, 300)
    same = bootstrap_compare(pick, 0.0, pick, 0.0, Y, C, ["full", "cheap"], n=200)
    assert same["accuracy_a_minus_b_ci95"] == [0.0, 0.0] and same["saving_a_minus_b_ci95"] == [0.0, 0.0]


def test_pca_projector_is_unit_norm_and_concat_is_unit_norm():
    X = np.random.default_rng(0).normal(size=(200, 20))
    Z = PCAProjector(5).fit(X).transform(X)
    assert Z.shape == (200, 5) and np.allclose(np.linalg.norm(Z, axis=1), 1)
    assert np.allclose(np.linalg.norm(concat_unit(Z, Z), axis=1), 1)


# --- end to end on synthetic files ------------------------------------------------------------------------------

def _load_script():
    spec = importlib.util.spec_from_file_location("p3b_routers", REPO / "scripts" / "p3b_routers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _files(tmp_path, n=900, flip_test=False):
    rng = np.random.default_rng(0)
    split = np.array(["train", "val", "test"])[rng.choice(3, n, p=[.6, .2, .2])]
    is_gen = rng.uniform(size=n) < 0.1
    easy = rng.uniform(size=n) < 0.5
    task = np.where(is_gen, "g", np.array(["t1", "t2"])[rng.integers(0, 2, n)])
    pool = pd.DataFrame({
        "query_id": [f"q{i:04d}" for i in range(n)], "task": task,
        "question_text": [("easy cat dog" if e else "hard 12 + 3 = what") + f" {i}" for i, e in enumerate(easy)],
        "context": [None] * n, "choices": [None if g else np.array(["a", "b"], dtype=object) for g in is_gen],
        "n_choices": np.where(is_gen, 0, 2), "split": split})
    pool.to_parquet(tmp_path / "pool.parquet")
    pd.DataFrame({"query_id": pool["query_id"][:300], "rb_mean_score": easy[:300].astype(float)}).to_parquet(tmp_path / "rb.parquet")
    dirs = {"trainval": {}, "test": {}}
    for v in ("full", "cheap"):
        if v == "full":
            soft = np.clip(0.85 + rng.normal(0, 0.05, n), 0, 1)
        else:
            soft = np.where(easy, 0.85, 0.2) + rng.normal(0, 0.05, n)
        correct = (rng.uniform(size=n) < soft).astype(int)
        for part, mask in (("trainval", split != "test"), ("test", split == "test")):
            c = 1 - correct if (flip_test and part == "test") else correct
            d = tmp_path / f"{part}_{v}"
            d.mkdir()
            pd.DataFrame({"query_id": pool["query_id"][mask], "variant": v, "task": task[mask], "correct": c[mask],
                          "soft": pd.array(np.where(is_gen, np.nan, soft)[mask], dtype="Float64"),
                          "n_ctx_tokens": 50, "n_gen_tokens": np.where(is_gen, 100, 0)[mask], "prompt_hash": "h",
                          "gold": "0", "pred": 0}).to_parquet(d / "outcomes.parquet")
            (d / "variant.json").write_text(json.dumps({"params": {"total": {"full": 100, "cheap": 50}[v]}}))
            dirs[part][v] = str(d)
    prof = tmp_path / "prof"
    prof.mkdir()
    (prof / "profiles.json").write_text(json.dumps({
        "full": {"prefill": {"32": {"median_ms": 10.0}, "128": {"median_ms": 40.0}}, "generate": {"decode_ms_per_tok": 30.0}},
        "cheap": {"prefill": {"32": {"median_ms": 5.0}, "128": {"median_ms": 20.0}}, "generate": {"decode_ms_per_tok": 15.0}}}))
    cfg = {"phase": "p3", "run_name": "routers_p3b", "seed": 0, "bootstrap": 60, "evaluate_test": True,
           "paths": {"results_root": str(tmp_path / "out")}, "pool": {"path": str(tmp_path / "pool.parquet")},
           "routerbench_labels": str(tmp_path / "rb.parquet"),
           "encoders": {"h": {"kind": "hashing", "n_features": 32}, "h2": {"kind": "hashing", "n_features": 16, "pca": 4}},
           "feature_sets": {"h": ["h"], "both": ["h", "h2"]}, "outcomes": dirs,
           "variant_profile_names": {"full": "full", "cheap": "cheap"}, "primary_cost_model": "dev",
           "profiles": {"dev": {"dir": str(prof)}, "missing": {"dir": None}}, "param_ratio": {"base": "dev"},
           "paired": {"ridge_alpha": [10.0, None], "knn_k": [20]},
           "run1_routers": {"feature_set": "h", "logreg_C": [1.0], "knn_k": [20], "mlp_hidden": 8, "mlp_alpha": [0.01], "mlp_seeds": [0]}}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path, cfg


def _run(mod, path, cfg):
    assert mod.main(["--config", str(path)]) == 0
    return sorted((Path(cfg["paths"]["results_root"]) / "p3").iterdir(), key=lambda p: p.stat().st_mtime_ns)[-1]


def test_p3b_end_to_end_finds_the_planted_per_query_signal(tmp_path):
    mod = _load_script()
    path, cfg = _files(tmp_path)
    out = _run(mod, path, cfg)
    for f in ("summary.csv", "criteria.json", "selection.json", "model_selection.json", "overhead_ms.json",
              "results_dev.json", "results_param_ratio.json", "curves_dev.csv", "encoders.json", "splits_accuracy.csv"):
        assert (out / f).exists(), f
    tab = pd.read_csv(out / "summary.csv")
    assert set(tab["population"]) == {"mc", "all_guarded"} and "missing" not in set(tab["cost_model"])
    assert {"paired_hier", "paired_prior", "paired_task_id", "paired_knn", "paired_hier_hard", "task_table", "logreg"} <= set(tab["router"])
    row = tab[(tab.cost_model == "dev") & (tab.population == "mc") & (tab.router == "paired_hier") & (tab.target == "iso_95pct")].iloc[0]
    assert row["saving_vs_unpruned"] > 0.1 and row["gain_over_hull_points"] > 0
    crit = json.loads((out / "criteria.json").read_text())
    assert crit["status"] == "evaluated" and set(crit) >= {"S1", "S2", "S3"}
    res = json.loads((out / "results_dev.json").read_text())
    g = res["populations"]["all_guarded"]
    # generation queries go to v0 for every policy: the cheap fixed variant keeps v0's generation accuracy
    assert g["static_test"]["cheap"]["accuracy"] > res["populations"]["mc"]["static_test"]["cheap"]["accuracy"] - 0.2
    assert "S2:iso_1pt" in res["populations"]["mc"]["comparisons"] or "S2:iso_95pct" in res["populations"]["mc"]["comparisons"]


def test_p3b_choices_do_not_depend_on_test_labels(tmp_path):
    mod = _load_script()
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    pa, ca = _files(tmp_path / "a")
    pb, cb = _files(tmp_path / "b", flip_test=True)
    oa, ob = _run(mod, pa, ca), _run(mod, pb, cb)
    assert json.loads((oa / "selection.json").read_text()) == json.loads((ob / "selection.json").read_text())
    ma, mb = json.loads((oa / "model_selection.json").read_text()), json.loads((ob / "model_selection.json").read_text())
    assert ma == mb


def test_p3b_without_primary_cost_model_reports_pending(tmp_path):
    mod = _load_script()
    path, cfg = _files(tmp_path)
    cfg["primary_cost_model"] = "missing"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    out = _run(mod, path, cfg)
    assert json.loads((out / "criteria.json").read_text())["status"] == "pending"
