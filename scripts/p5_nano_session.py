"""P5 (Jetson Nano 4 GB, CPU): edge measurements of the nested FLAP ladder with llama.cpp (+ QACR nested patch).

Runs inside the measurement container on the Nano (jetson/README in notes/jetson_runbook.md). Every measurement is a
fresh qacr-bench process; a background thread samples the module's INA3221 power monitor every 20 ms for the whole
session, and energy is integrated over the wall-clock windows qacr-bench reports.

Steps (``--steps``, comma-separated, each resumable; outputs in results/p5/<run_id>/):
  smoke    one short measurement per variant -> speed, projected durations of the other steps
  verify   logits of the nested model (every variant) vs the stand-alone pruned files: must be bit-identical on the
           device; top-1 agreement with the laptop's Q8_0 logits (cross-platform) is reported
  profile  deployment mode A (nested): prefill latency per prompt length + decode ms/token per variant,
           ``rounds`` rounds in forward/reverse order, cool-down between processes -> profiles.json (the P3b cost
           model, same schema as the laptop CPU session) with energy per query; drift.json; VALID.md/PRELIMINARY.md
  accept   acceptance check of the nested runtime: nested vs stand-alone pruned file, back-to-back, per variant
           (target: within +-5%)
  swap     deployment mode C: model load time per stand-alone file, cold (page cache dropped) and warm
  live     live multiple-choice scoring of exported test questions (every question on every variant, interleaved so
           the variant switches between queries) -> live.jsonl for the live-vs-replay check on the laptop
  router   router overhead on this CPU, batch 1: token-embedding features (tokenise, gather + mean of the served
           model's embedding rows, PCA-128, handcrafted, linear heads) and, if installed, MiniLM -> router.json
Memory (process peak RSS, MemAvailable) is recorded for every process.

Usage (inside the container): python3 scripts/p5_nano_session.py --config configs/p5_nano_session.yaml --steps smoke
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from qacr.common.config import load_config  # noqa: E402
from qacr.common.logging_utils import close_logger, get_logger  # noqa: E402
from qacr.common.run import start_run  # noqa: E402
from qacr.profiling.jetson_power import (PowerSampler, cpu_state, discover_rails, drop_page_cache, energy_j,  # noqa: E402
                                         input_rail, meminfo)

STEPS = ("smoke", "verify", "profile", "accept", "swap", "live", "router")


def schedule(variants: list[str], rounds: int) -> list[tuple[int, str]]:
    out = []
    for r in range(rounds):
        out.extend((r, v) for v in (variants if r % 2 == 0 else list(reversed(variants))))
    return out


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def finished(path: Path) -> bool:
    if not path.exists():
        return False
    rows = read_jsonl(path)
    return bool(rows) and rows[-1].get("kind") == "end" and rows[-1].get("rc") == 0


class Session:
    def __init__(self, cfg: dict, run, log):
        self.cfg, self.run, self.log = cfg, run, log
        self.bench = str(REPO / cfg["bench"]) if not Path(cfg["bench"]).is_absolute() else cfg["bench"]
        md = Path(cfg["models_dir"])
        self.models = md if md.is_absolute() else REPO / md
        self.stem = cfg.get("stem", "smollm2-1.7b")
        self.qtype = cfg.get("qtype", "q8_0")
        self.names = ["full"] + list(cfg["variants"])            # index = nested variant id
        self.profile_names = cfg["profile_names"]                 # nested name -> P3b profile name
        self.threads = int(cfg["threads"])
        self.env = {**os.environ, "LLAMA_GRAPH_REUSE_DISABLE": "1"}
        rails = discover_rails()
        self.rail = input_rail(rails)
        if self.rail is None and cfg["power"].get("require_input_rail", True):
            raise SystemExit("no INA3221 input rail (POM_5V_IN / VDD_IN) found in sysfs; is /sys visible in the container?")
        self.sampler = PowerSampler(rails, float(cfg["power"]["interval_s"])) if rails else None
        self.idle_w = None
        self.state_log = run.path("state.jsonl")
        self.launched = 0

    # --- files -------------------------------------------------------------------------------------------
    def nested_file(self) -> Path:
        return self.models / f"{self.stem}-nested-{self.qtype}.gguf"

    def pruned_file(self, name: str) -> Path:
        return self.models / (f"{self.stem}-perm-{self.qtype}.gguf" if name == "full" else f"{self.stem}-{name}-{self.qtype}.gguf")

    # --- process launch ----------------------------------------------------------------------------------
    def bench_proc(self, tag: str, model: Path, args: list[str], out: Path, cooldown: bool = True) -> list[dict]:
        if finished(out):
            self.log.info("[%s] already measured (resume)", tag)
            return read_jsonl(out)
        cd = float(self.cfg.get("cooldown_s", 0))
        if cooldown and self.launched and cd > 0:
            time.sleep(cd)
        self.launched += 1
        before = {"t": time.time(), "tag": tag, "when": "before", **cpu_state(), "mem": meminfo()}
        if self.cfg.get("require_clocks_locked", True) and not before["clocks_locked"]:
            raise SystemExit("CPU clocks are not locked (scaling_min_freq != scaling_max_freq). Run `sudo jetson_clocks` "
                             "on the host and start again.")
        cmd = [self.bench, "-m", str(model), "--out", str(out), "--threads", str(self.threads), *args]
        t0 = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True, env=self.env)
        after = {"t": time.time(), "tag": tag, "when": "after", **cpu_state(), "mem": meminfo()}
        with self.state_log.open("a") as f:
            f.write(json.dumps(before) + "\n" + json.dumps(after) + "\n")
        (out.parent / (out.name + ".stderr.txt")).write_text(res.stderr[-20000:])
        if res.returncode != 0 or not finished(out):
            raise SystemExit(f"[{tag}] qacr-bench failed (rc {res.returncode}); see {out.name}.stderr.txt")
        self.log.info("[%s] done in %.0fs", tag, time.perf_counter() - t0)
        return read_jsonl(out)

    # --- energy ------------------------------------------------------------------------------------------
    def energy(self, t0: float, t1: float) -> dict:
        if self.sampler is None or self.rail is None:
            return {}
        e = energy_j(self.sampler.samples, self.rail.name, t0, t1)
        if self.idle_w is not None and e["joules"] == e["joules"]:
            e["net_joules"] = e["joules"] - self.idle_w * (t1 - t0)
        return e

    def measure_idle(self) -> None:
        f = self.run.path("idle.json")
        if f.exists():
            self.idle_w = json.loads(f.read_text())["idle_w"]
            return
        secs = float(self.cfg["power"]["idle_s"])
        self.log.info("measuring idle power for %.0fs (do not touch the board)", secs)
        t0 = time.time()
        time.sleep(secs)
        e = energy_j(self.sampler.samples, self.rail.name, t0, time.time()) if self.sampler and self.rail else {}
        self.idle_w = e.get("mean_w")
        self.run.write_json("idle.json", {"idle_w": self.idle_w, "seconds": secs, "rail": self.rail.name if self.rail else None,
                                          **cpu_state()})
        self.log.info("idle power %.3f W", self.idle_w or float("nan"))

    # --- steps -------------------------------------------------------------------------------------------
    def step_smoke(self) -> None:
        d = self.run.path("smoke"); d.mkdir(exist_ok=True)
        s = self.cfg["smoke"]
        rows = self.bench_proc("smoke", self.nested_file(),
                               ["--mode", "bench", "--variants", ",".join(map(str, range(len(self.names)))),
                                "--lens", ",".join(map(str, s["lens"])), "--gen", str(s["gen"]), "--warmup", "0",
                                "--reps", "1", "--ctx", str(self.cfg.get("n_ctx_bench", 1024))], d / "smoke.jsonl", cooldown=False)
        pre = {(r["variant"], r["len"]): r["median_ms"] for r in rows if r["kind"] == "prefill"}
        dec = {r["variant"]: r["median_ms_per_tok"] for r in rows if r["kind"] == "decode"}
        meta = rows[0]
        L = max(s["lens"])
        tok_s = {self.names[v]: L / (pre[(v, L)] / 1000) for v in range(len(self.names))}
        # projected durations
        p = self.cfg["profile"]
        per_proc = []
        for v in range(len(self.names)):
            ms_per_tok = pre[(v, L)] / L
            pre_ms = sum(p["lens"]) * ms_per_tok * (p["warmup"] + p["reps"])
            dec_ms = (128 * ms_per_tok + p["gen"] * dec[v]) * (p["warmup"] + p["reps"])
            per_proc.append((pre_ms + dec_ms) / 1000 + meta["load_ms"] / 1000)
        n_proc = p["rounds"]
        proj = {"profile_min": (n_proc * sum(per_proc) + (n_proc * len(per_proc) - 1) * self.cfg["cooldown_s"]) / 60}
        out = {"prefill_tokens_per_s_at_%d" % L: tok_s, "decode_ms_per_tok": {self.names[v]: dec[v] for v in dec},
               "load_ms": meta["load_ms"], "system": meta.get("system"), "projected": proj,
               "rss_after_load_kb": meta.get("rss_after_load_kb"), "end": rows[-1]}
        self.run.write_json("smoke.json", out)
        self.log.info("smoke: prefill tok/s %s, decode ms/tok %s; projected profile step %.0f min",
                      {k: round(x, 1) for k, x in tok_s.items()}, {k: round(x) for k, x in out["decode_ms_per_tok"].items()},
                      proj["profile_min"])

    def step_verify(self) -> None:
        d = self.run.path("verify"); d.mkdir(exist_ok=True)
        seqs = self.models / "verify_sequences.txt"
        ref_path = self.models / "verify_reference_q8_0.json"
        n = len(self.names)
        rows = self.bench_proc("verify_nested", self.nested_file(),
                               ["--mode", "logits", "--variants", ",".join(map(str, range(n))), "--queries", str(seqs)],
                               d / "nested.jsonl", cooldown=False)
        import numpy as np  # verify only (numpy is in the container)
        n_vocab = rows[0]["n_vocab"]
        nested = np.fromfile(str(d / "nested.jsonl") + ".f32", dtype=np.float32).reshape(n, -1, n_vocab)
        ref = json.loads(ref_path.read_text()) if ref_path.exists() else None
        report = {"variants": {}}
        ok = True
        for k, name in enumerate(self.names):
            self.bench_proc(f"verify_pruned_{name}", self.pruned_file(name), ["--mode", "logits", "--variants", "0",
                            "--queries", str(seqs)], d / f"pruned_{name}.jsonl", cooldown=False)
            pruned = np.fromfile(str(d / f"pruned_{name}.jsonl") + ".f32", dtype=np.float32).reshape(-1, n_vocab)
            same = bool(np.array_equal(nested[k], pruned))
            entry = {"nested_equals_pruned_bitwise": same, "max_abs_diff": float(np.abs(nested[k] - pruned).max())}
            if ref is not None:
                lap = np.asarray(ref["argmax"][name])
                entry["top1_agreement_with_laptop"] = float((nested[k].argmax(-1) == lap).mean())
            ok &= same
            report["variants"][name] = entry
            self.log.info("verify %s: nested==pruned %s %s", name, same,
                          f"(top-1 vs laptop {entry.get('top1_agreement_with_laptop', float('nan')):.4f})")
        report["passed"] = bool(ok)
        self.run.write_json("verify.json", report)
        for f in d.glob("*.f32"):
            f.unlink()
        if not ok:
            raise SystemExit("verify FAILED: the nested runtime does not reproduce the pruned files on this device")

    def _bench_args(self, p: dict, variant: int) -> list[str]:
        return ["--mode", "bench", "--variants", str(variant), "--lens", ",".join(map(str, p["lens"])), "--gen", str(p["gen"]),
                "--warmup", str(p["warmup"]), "--reps", str(p["reps"]), "--ctx", str(self.cfg.get("n_ctx_bench", 1024))]

    def _summarise(self, rows: list[dict]) -> dict:
        out = {"prefill": {}, "decode": None, "meta": rows[0], "end": rows[-1]}
        for r in rows:
            if r["kind"] == "prefill":
                es = [self.energy(a, b) for a, b in zip(r["t0"], r["t1"])]
                out["prefill"][str(r["len"])] = {"median_ms": r["median_ms"], "ms": r["ms"],
                                                 "net_j": statistics.median([e.get("net_joules", float("nan")) for e in es]) if es and es[0] else None,
                                                 "gross_j": statistics.median([e["joules"] for e in es]) if es and es[0] else None}
            elif r["kind"] == "decode":
                es = [self.energy(a, b) for a, b in zip(r["t0"], r["t1"])]
                out["decode"] = {"median_ms_per_tok": r["median_ms_per_tok"], "ms_per_tok": r["ms_per_tok"],
                                 "net_j_per_tok": statistics.median([e.get("net_joules", float("nan")) / r["gen"] for e in es]) if es and es[0] else None}
        return out

    def step_profile(self) -> None:
        d = self.run.path("profile"); d.mkdir(exist_ok=True)
        p = self.cfg["profile"]
        per_round: dict[str, list[dict]] = {n: [] for n in self.names}
        for r, name in schedule(self.names, int(p["rounds"])):
            rows = self.bench_proc(f"profile_r{r}_{name}", self.nested_file(), self._bench_args(p, self.names.index(name)),
                                   d / f"r{r}_{name}.jsonl")
            per_round[name].append(self._summarise(rows))
        tol = float(self.cfg.get("drift_tolerance", 0.10))
        table = json.loads((self.models / "ladder_table.json").read_text()) if (self.models / "ladder_table.json").exists() else {}
        profiles, drift = {}, {}
        for name, rs in per_round.items():
            pre, dr = {}, {}
            for L in map(str, p["lens"]):
                xs = [x["prefill"][L]["median_ms"] for x in rs]
                m = statistics.median(xs)
                js = [x["prefill"][L]["net_j"] for x in rs if x["prefill"][L]["net_j"] is not None]
                pre[L] = {"median_ms": m, "rounds_ms": xs, "net_j": statistics.median(js) if js else None}
                dr[f"prefill_{L}"] = (max(xs) - min(xs)) / m
            dec = [x["decode"]["median_ms_per_tok"] for x in rs]
            m = statistics.median(dec)
            dr["decode"] = (max(dec) - min(dec)) / m
            dj = [x["decode"]["net_j_per_tok"] for x in rs if x["decode"]["net_j_per_tok"] is not None]
            profiles[self.profile_names[name]] = {
                "prefill": pre, "generate": {"decode_ms_per_tok": m, "rounds_ms_per_tok": dec,
                                             "net_j_per_tok": statistics.median(dj) if dj else None},
                "n_params": (table.get(name) or {}).get("n_params"), "model_bytes": (table.get(name) or {}).get("model_bytes"),
                "rounds": len(rs), "device": "jetson_nano_cpu", "runtime": "llama.cpp b12273 + qacr nested, Q8_0, mode A",
                "peak_rss_kb": [x["end"].get("vm_hwm_kb") for x in rs]}
            drift[name] = {"relative_spread": dr, "max": max(dr.values()), "within_tolerance": max(dr.values()) <= tol}
        self.run.write_json("profiles.json", profiles)
        self.run.write_json("drift.json", drift)
        ok = all(x["within_tolerance"] for x in drift.values())
        self.run.path("VALID.md" if ok else "PRELIMINARY.md").write_text(
            "# VALID\n\nEvery quantity agrees across rounds within the drift tolerance.\n" if ok else
            "# PRELIMINARY - drift above tolerance\n\n" + "\n".join(f"- {n}: max relative spread {x['max']:.3f}"
                                                                    for n, x in drift.items() if not x["within_tolerance"]) + "\n")
        for name, pr in profiles.items():
            self.log.info("[%s] decode %.0f ms/tok, prefill %s ms", name, pr["generate"]["decode_ms_per_tok"],
                          {L: round(x["median_ms"]) for L, x in pr["prefill"].items()})
        self.log.info("profile %s", "VALID" if ok else "PRELIMINARY (drift above tolerance)")

    def step_accept(self) -> None:
        d = self.run.path("accept"); d.mkdir(exist_ok=True)
        a = self.cfg["accept"]
        res = {}
        for name in self.names:
            k = self.names.index(name)
            pairs = []
            for rep, order in enumerate((("nested", "pruned"), ("pruned", "nested"))):
                got = {}
                for which in order:
                    model = self.nested_file() if which == "nested" else self.pruned_file(name)
                    rows = self.bench_proc(f"accept_{name}_{which}_{rep}", model,
                                           self._bench_args(a, k if which == "nested" else 0), d / f"{name}_{which}_{rep}.jsonl")
                    got[which] = self._summarise(rows)
                pairs.append(got)
            ratios = {}
            for L in map(str, a["lens"]):
                ratios[f"prefill_{L}"] = statistics.median(p["nested"]["prefill"][L]["median_ms"] / p["pruned"]["prefill"][L]["median_ms"] for p in pairs)
            ratios["decode"] = statistics.median(p["nested"]["decode"]["median_ms_per_tok"] / p["pruned"]["decode"]["median_ms_per_tok"] for p in pairs)
            within = all(abs(x - 1) <= float(a["tolerance"]) for x in ratios.values())
            res[name] = {"nested_over_pruned": ratios, "within_tolerance": within,
                         "rss_nested_kb": [p["nested"]["end"].get("vm_hwm_kb") for p in pairs],
                         "rss_pruned_kb": [p["pruned"]["end"].get("vm_hwm_kb") for p in pairs]}
            self.log.info("accept %s: nested/pruned %s -> %s", name, {k2: round(v, 3) for k2, v in ratios.items()},
                          "OK" if within else "OUTSIDE tolerance")
        res["passed"] = all(v["within_tolerance"] for v in res.values() if isinstance(v, dict))
        self.run.write_json("accept.json", res)

    def step_swap(self) -> None:
        d = self.run.path("swap"); d.mkdir(exist_ok=True)
        out = {"page_cache_dropped": None, "files": {}}
        files = [("nested", self.nested_file())] + [(n, self.pruned_file(n)) for n in self.names]
        for rep in range(int(self.cfg["swap"]["repeats"])):
            for name, f in files:
                for kind in ("cold", "warm"):
                    if kind == "cold":
                        dropped = drop_page_cache()
                        out["page_cache_dropped"] = dropped if out["page_cache_dropped"] is None else (out["page_cache_dropped"] and dropped)
                    rows = self.bench_proc(f"swap_{name}_{kind}_{rep}", f, ["--mode", "load"], d / f"{name}_{kind}_{rep}.jsonl",
                                           cooldown=False)
                    load = next(r for r in rows if r["kind"] == "load")
                    meta = rows[0]
                    e = self.energy(meta["t_load0"], meta["t_load1"])
                    out["files"].setdefault(name, {"bytes": f.stat().st_size, "cold": [], "warm": []})[kind].append(
                        {"load_ms": load["load_ms"], "first_prefill32_ms": load["first_prefill32_ms"],
                         "time_to_first_prefill_ms": load["load_ms"] + load["first_prefill32_ms"],
                         "load_net_j": e.get("net_joules"), "vm_hwm_kb": rows[-1].get("vm_hwm_kb")})
        for name, v in out["files"].items():
            for kind in ("cold", "warm"):
                v[f"{kind}_median_load_ms"] = statistics.median(x["load_ms"] for x in v[kind])
                v[f"{kind}_median_ttfp_ms"] = statistics.median(x["time_to_first_prefill_ms"] for x in v[kind])
            # weights are memory-mapped: loading is lazy, so the swap penalty is the cold-minus-warm time to the
            # first (32-token) prefill, i.e. reading the weights from storage when they are not in the page cache
            v["swap_penalty_ms"] = v["cold_median_ttfp_ms"] - v["warm_median_ttfp_ms"]
            self.log.info("swap %s: time to first prefill cold %.0f ms, warm %.0f ms -> penalty %.0f ms (%.2f GB)", name,
                          v["cold_median_ttfp_ms"], v["warm_median_ttfp_ms"], v["swap_penalty_ms"], v["bytes"] / 1e9)
        out["mem_total_kb"] = meminfo().get("MemTotal_kb")
        out["mode_b_all_resident_bytes"] = sum(self.pruned_file(n).stat().st_size for n in self.names)
        self.run.write_json("swap.json", out)

    def step_live(self) -> None:
        d = self.run.path("live"); d.mkdir(exist_ok=True)
        lv = self.cfg["live"]
        src = self.models / lv["queries_file"]
        qs = read_jsonl(src)[: int(lv.get("max_questions", 10**9))]
        lines = [{**q, "variant": k} for q in qs for k in range(len(self.names))]
        random.Random(int(self.cfg["seed"])).shuffle(lines)   # interleave variants: every query may switch variant
        qfile = d / "queries_expanded.jsonl"
        qfile.write_text("\n".join(json.dumps({"id": x["id"], "variant": x["variant"], "ctxs": x["ctxs"], "conts": x["conts"]})
                                   for x in lines) + "\n")
        rows = self.bench_proc("live", self.nested_file(), ["--mode", "score", "--queries", str(qfile), "--ctx", str(lv["n_ctx"])],
                               d / "live_raw.jsonl", cooldown=False)
        out = []
        for r in rows:
            if "loglik" not in r:
                continue
            e1 = self.energy(r["t0"], r["t_prefill"])
            e2 = self.energy(r["t0"], r["t1"])
            out.append({**r, "variant_name": self.names[r["variant"]], "prefill_net_j": e1.get("net_joules"),
                        "total_net_j": e2.get("net_joules")})
        with self.run.path("live.jsonl").open("w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        self.log.info("live: %d scored (question, variant) pairs, median prefill %.0f ms", len(out),
                      statistics.median(r["prefill_ms"] for r in out) if out else float("nan"))

    def step_router(self) -> None:
        """Per-query router cost on the device CPU (single thread of the driver, nothing else running)."""
        import numpy as np
        from tokenizers import Tokenizer

        sys.path.insert(0, str(REPO / "src"))
        from qacr.router.features import handcrafted
        r = self.cfg["router"]
        probe = self.models / "router_probe"
        tok = Tokenizer.from_file(str(probe / "tokenizer.json"))
        table = np.load(probe / "embed_f16.npy", mmap_mode="r")          # resident with the model in deployment
        q = json.loads((probe / "queries.json").read_text())
        texts, n_choices = q["texts"], np.asarray(q["n_choices"])
        rng = np.random.default_rng(0)
        d, k = table.shape[1], int(r["pca_dims"])
        pca_mean = rng.standard_normal(d).astype(np.float32)
        pca_w = rng.standard_normal((d, k)).astype(np.float32)
        n_heads = int(r["n_linear_heads"])                                  # task classifier + one ridge head per variant
        head_w = rng.standard_normal((k + 6, n_heads)).astype(np.float32)

        def token_embedding_router(text: str, nc: int) -> np.ndarray:
            ids = tok.encode(text, add_special_tokens=False).ids
            v = np.asarray(table[ids], dtype=np.float32).mean(axis=0)
            v /= max(float(np.linalg.norm(v)), 1e-12)
            z = (v - pca_mean) @ pca_w
            z /= max(float(np.linalg.norm(z)), 1e-12)
            x = np.concatenate([z, handcrafted([text], np.asarray([nc]))[0].astype(np.float32)])
            return x @ head_w

        out = {"n_queries": len(texts), "token_embedding": {}, "minilm": None}
        for name, fn in (("token_embedding", token_embedding_router),):
            for t, nc in zip(texts[: int(r["warmup"])], n_choices):
                fn(t, nc)
            ms = []
            for rep in range(int(r["reps"])):
                for t, nc in zip(texts, n_choices):
                    t0 = time.perf_counter()
                    fn(t, nc)
                    ms.append((time.perf_counter() - t0) * 1000)
            out[name] = {"median_ms": statistics.median(ms), "p90_ms": sorted(ms)[int(0.9 * (len(ms) - 1))], "n": len(ms)}
            self.log.info("router %s: median %.2f ms/query (p90 %.2f)", name, out[name]["median_ms"], out[name]["p90_ms"])
        try:
            from sentence_transformers import SentenceTransformer  # optional: only if installed in the container
            model = SentenceTransformer(r["minilm"], device="cpu")
            for t in texts[: int(r["warmup"])]:
                model.encode([t])
            ms = []
            for t in texts:
                t0 = time.perf_counter()
                model.encode([t], batch_size=1, normalize_embeddings=True, show_progress_bar=False)
                ms.append((time.perf_counter() - t0) * 1000)
            out["minilm"] = {"median_ms": statistics.median(ms), "p90_ms": sorted(ms)[int(0.9 * (len(ms) - 1))], "n": len(ms)}
            self.log.info("router minilm: median %.1f ms/query", out["minilm"]["median_ms"])
        except ImportError:
            self.log.info("router minilm: sentence-transformers not installed in the container; skipped")
        self.run.write_json("router.json", out)

    def save_power(self) -> None:
        if self.sampler is None:
            return
        p = self.run.path("power.csv.gz")
        names = [r.name for r in self.sampler.rails]
        mode = "at" if p.exists() else "wt"
        with gzip.open(p, mode, newline="") as f:
            w = csv.writer(f)
            if mode == "wt":
                w.writerow(["unix_time"] + [f"{n}_mw" for n in names])
            for t, row in self.sampler.samples:
                w.writerow([f"{t:.4f}"] + [row.get(n) for n in names])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", required=True, help=f"comma-separated subset of {','.join(STEPS)}")
    ap.add_argument("--set", action="append", default=[], dest="overrides")
    ap.add_argument("--run-id", default=None, help="resume / add steps to an existing session")
    args = ap.parse_args(argv)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    bad = [s for s in steps if s not in STEPS]
    if bad:
        raise SystemExit(f"unknown steps {bad}; choose from {STEPS}")
    cfg = load_config(args.config, args.overrides)
    run = start_run(cfg, run_id=args.run_id, argv=sys.argv)
    log = get_logger("p5.nano", run.path("run.log"))
    host = REPO / cfg.get("host_state_file", "jetson/host_state.json")
    if host.exists():
        run.write_json(f"host_state_{int(time.time())}.json", json.loads(host.read_text()))
    elif cfg.get("require_host_state", True):
        log.error("%s missing: run jetson/host_prepare.sh on the host first (power mode, clocks, fan)", host)
        close_logger(log)
        return 5
    s = Session(cfg, run, log)
    if s.sampler:
        s.sampler.start()
    code = 0
    try:
        if s.sampler:
            s.measure_idle()
        for step in steps:
            log.info("=== step %s ===", step)
            getattr(s, f"step_{step}")()
            run.path(f"DONE_{step}").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    except SystemExit as e:
        log.error("%s", e)
        code = 1
    finally:
        if s.sampler:
            s.sampler.stop()
            s.save_power()
        log.info("run dir: %s", run.dir)
        close_logger(log)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
