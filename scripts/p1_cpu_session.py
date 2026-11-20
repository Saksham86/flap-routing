"""P1 (edge device): one controlled CPU timing session for the router ladder -> the CPU cost model for P3b.

Protocol (fixes the problems that invalidated the October CPU runs):
  * every (round, variant) runs scripts/p1_profile.py in a FRESH process (no allocator/cache carry-over);
  * rounds alternate order: forward, reverse, forward, ... so v0 is measured first and last (drift check);
  * mains power is required in every run (p1_profile exits with code 3 on battery, and the session stops);
  * turbo boost must be off (Windows 'Maximum processor state' on mains <= 99%, else exit code 4), and an idle
    cool-down precedes every measurement after the first: two sessions on 2026-11-20 drifted by 20-44% (cold start)
    and 13-15% (thermal throttling after ~40 min of load) with turbo on and no pauses;
  * prompt lengths cover the short multiple-choice prompts (32/64 tokens) instead of extrapolating below 128;
  * the merged profile is the median over rounds; per quantity, the spread between rounds is the drift.
    The session is VALID only if every drift is within `drift_tolerance`; otherwise PRELIMINARY.md is written.
Do not use the laptop for anything else while it runs.

Outputs in results/p1/<run_id>/: profiles.json (same schema as P1 profiles, usable as a P3b cost model),
  session.csv, drift.json, rounds/ (each per-variant run), VALID.md or PRELIMINARY.md

Usage: python scripts/p1_cpu_session.py --config configs/p1_cpu_session.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import re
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


def max_processor_state() -> int | None:
    """Windows 'Maximum processor state' on mains power (%), or None if it cannot be read (non-Windows, no powercfg).

    100% lets the CPU turbo above its base clock, so speed depends on temperature; <= 99% disables turbo boost."""
    if sys.platform != "win32":
        return None
    try:
        out = subprocess.run(["powercfg", "/query", "SCHEME_CURRENT", "SUB_PROCESSOR", "PROCTHROTTLEMAX"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_max_processor_state(out)


def parse_max_processor_state(powercfg_output: str) -> int | None:
    m = re.search(r"Current AC Power Setting Index:\s*0x([0-9a-fA-F]+)", powercfg_output)
    return int(m.group(1), 16) if m else None


def schedule(variants: list[str], rounds: int) -> list[tuple[int, str]]:
    """Forward, reverse, forward, ...: [(round, variant), ...]."""
    out = []
    for r in range(rounds):
        out.extend((r, v) for v in (variants if r % 2 == 0 else list(reversed(variants))))
    return out


def merge(per_round: dict[str, list[dict]], tolerance: float) -> tuple[dict, dict]:
    """per_round[variant] = [profile dict of round 0, round 1, ...] -> (merged profiles, drift report)."""
    merged, drift = {}, {}
    for v, profs in per_round.items():
        lens = sorted({int(L) for p in profs for L in p["prefill"]})
        pre, dr = {}, {}
        for L in lens:
            xs = [float(p["prefill"][str(L)]["median_ms"] if str(L) in p["prefill"] else p["prefill"][L]["median_ms"]) for p in profs]
            m = statistics.median(xs)
            pre[str(L)] = {"median_ms": m, "rounds_ms": xs}
            dr[f"prefill_{L}"] = (max(xs) - min(xs)) / m if m else 0.0
        dec = [float(p["generate"]["decode_ms_per_tok"]) for p in profs]
        m = statistics.median(dec)
        dr["decode"] = (max(dec) - min(dec)) / m if m else 0.0
        merged[v] = {"prefill": pre, "generate": {"decode_ms_per_tok": m, "rounds_ms_per_tok": dec},
                     "n_params": profs[0].get("n_params"), "rounds": len(profs),
                     "power": [{"before": p.get("power_before"), "after": p.get("power_after")} for p in profs]}
        drift[v] = {"relative_spread": dr, "max": max(dr.values()), "within_tolerance": max(dr.values()) <= tolerance}
    return merged, drift


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], dest="overrides")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    run = start_run(cfg, run_id=args.run_id, argv=sys.argv)
    log = get_logger("p1.cpu_session", run.path("run.log"))
    rounds_root = run.path("rounds")
    prof = cfg["profile"]
    common = ["--set", f"plans_dir={cfg['plans_dir']}", "--set", f"paths.results_root={rounds_root}",
              "--set", f"profile.prompt_lens={json.dumps(prof['prompt_lens'])}", "--set", f"profile.gen_tokens={prof['gen_tokens']}",
              "--set", f"profile.warmup={prof['warmup']}", "--set", f"profile.reps={prof['reps']}",
              "--set", f"require_ac_power={str(cfg.get('require_ac_power', True)).lower()}",
              "--set", f"seed={cfg['seed']}"]
    if cfg.get("threads"):
        common += ["--set", f"threads={cfg['threads']}"]
    order = schedule(list(cfg["variants"]), int(cfg.get("rounds", 2)))
    log.info("schedule: %s", order)
    state = max_processor_state()
    run.write_json("processor_state_start.json", {"max_processor_state_ac_pct": state})
    if cfg.get("require_turbo_off", False) and state is not None and state >= 100:
        log.error("Maximum processor state on mains power is %d%%: turbo boost is on. Set it to 99%% "
                  "(Power Options > Processor power management) and run again.", state)
        close_logger(log)
        return 4
    log.info("maximum processor state (AC): %s%%", state)
    cooldown = float(cfg.get("cooldown_s", 0))
    launched = 0
    per_round: dict[str, list[dict]] = {v: [] for v in cfg["variants"]}
    rows = []
    for r, v in order:
        run_id = f"r{r}_{v}"
        out_dir = rounds_root / "p1" / run_id
        if (out_dir / "profiles.json").exists() and v in json.loads((out_dir / "profiles.json").read_text(encoding="utf-8")):
            log.info("[%s] already measured (resume)", run_id)
        else:
            if launched and cooldown > 0:
                log.info("cooling down %.0fs", cooldown)
                time.sleep(cooldown)
            launched += 1
            t0 = time.perf_counter()
            out_dir.mkdir(parents=True, exist_ok=True)  # start_run: an empty dir under a fixed run id = first run
            cmd =[sys.executable, str(REPO / "scripts" / "p1_profile.py"), "--config", cfg["profile_config"],
                   "--run-id", run_id, "--set", f"variants={json.dumps([v])}", *common]
            code = subprocess.run(cmd, cwd=REPO).returncode
            if code != 0:
                log.error("[%s] p1_profile exited with %d%s", run_id, code, " (on battery)" if code == 3 else "")
                close_logger(log)
                return code
            log.info("[%s] done in %.0fs", run_id, time.perf_counter() - t0)
        p = json.loads((out_dir / "profiles.json").read_text(encoding="utf-8"))[v]
        per_round[v].append(p)
        rows.append({"round": r, "variant": v, "decode_ms_per_tok": p["generate"]["decode_ms_per_tok"],
                     **{f"prefill_ms_{L}": p["prefill"][str(L)]["median_ms"] for L in prof["prompt_lens"]},
                     "on_ac_power": (p.get("power_before") or {}).get("on_ac_power"),
                     "cpu_percent_performance": (p.get("power_before") or {}).get("cpu_percent_performance")})
    run.write_json("processor_state_end.json", {"max_processor_state_ac_pct": max_processor_state()})
    merged, drift = merge(per_round, float(cfg.get("drift_tolerance", 0.10)))
    run.write_json("profiles.json", merged)
    run.write_json("drift.json", drift)
    with run.path("session.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    ok = all(d["within_tolerance"] for d in drift.values())
    note = "VALID.md" if ok else "PRELIMINARY.md"
    run.path(note).write_text(
        ("# VALID\n\nEvery quantity agrees across rounds within the drift tolerance.\n" if ok else
         "# PRELIMINARY — drift above tolerance\n\n" + "\n".join(f"- {v}: max relative spread {d['max']:.3f}"
                                                               for v, d in drift.items() if not d["within_tolerance"]) + "\n"),
        encoding="utf-8")
    for v, m in merged.items():
        log.info("[%s] decode %.1f ms/tok, prefill %s, max drift %.3f", v, m["generate"]["decode_ms_per_tok"],
                 {L: round(x["median_ms"]) for L, x in m["prefill"].items()}, drift[v]["max"])
    log.info("session %s", "VALID" if ok else "PRELIMINARY (drift above tolerance)")
    close_logger(log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
