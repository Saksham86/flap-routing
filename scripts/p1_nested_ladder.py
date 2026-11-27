"""P1/P4 (CPU): nested, hardware-aligned FLAP ladder from saved FLAP scores (no new calibration pass).

Input: the FLAP scores of the in-domain-calibrated run (results/p1/20261021-125817_flap_taskcal/scores.safetensors)
and the base model. For every ratio: FLAP's masks with each layer's MLP width rounded to a multiple of 64 (heads
unchanged), compensation biases recomputed for the aligned masks, and checks that the variants are nested
prefixes of one per-layer importance order (the property the nested runtime relies on).

Outputs in results/p1/<run_id>/:
  plans/flapnest_<ratio>.safetensors   PrunePlan files (same format as every other plan; used by P2 outcome runs)
  order.safetensors                    head_order [L, H], chan_order [L, I] (int64)
  ladder.json                          per ratio: requested / achieved ratio, kept heads and channels per layer,
                                       channels added / removed by rounding relative to FLAP's own masks
Plans are copied to ${QACR_PLANS_DIR} if set (Drive path used by Colab outcome runs).

Usage: python scripts/p1_nested_ladder.py --config configs/p1_nested_ladder.yaml
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from qacr.common.config import get_dotted, load_config  # noqa: E402
from qacr.common.logging_utils import close_logger, get_logger  # noqa: E402
from qacr.common.run import start_run  # noqa: E402
from qacr.common.seed import seed_everything  # noqa: E402
from qacr.pruning.nested import nested_plans, prefix_counts  # noqa: E402
from qacr.runtime.variants import parse_dtype  # noqa: E402


def load_scores(path: Path, model) -> dict:
    from safetensors.torch import load_file
    raw = load_file(str(path))
    c = model.config
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return {**raw, "head_dim": head_dim, "n_heads": c.num_attention_heads}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], dest="overrides")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg["seed"])
    run = start_run(cfg, run_id=args.run_id, argv=sys.argv)
    log = get_logger("p1_nested", run.path("run.log"))

    from transformers import AutoModelForCausalLM
    base_id = cfg["base"]["path"]
    model = AutoModelForCausalLM.from_pretrained(base_id, revision=cfg["base"].get("revision"),
                                                 dtype=parse_dtype(cfg["base"].get("dtype", "float16"))).eval()
    scores = load_scores(REPO / cfg["scores"], model)
    ratios = [float(r) for r in cfg["ratios"]]
    tag = cfg.get("tag", "flapnest")
    multiple = int(cfg.get("multiple", 64))

    plans, head_order, chan_order = nested_plans(model, scores, ratios, multiple=multiple, tag=tag,
                                                 meta={"base": base_id, "scores": cfg["scores"]})
    plan_dir = run.path("plans")
    plan_dir.mkdir(exist_ok=True)
    from safetensors.torch import save_file
    save_file({"head_order": head_order.contiguous(), "chan_order": chan_order.contiguous()}, str(run.path("order.safetensors")))

    ladder = {"tag": tag, "multiple": multiple, "scores": cfg["scores"], "variants": []}
    for plan in plans:
        name = f"{tag}_{plan.ratio:.2f}"
        plan.save(plan_dir / f"{name}.safetensors")
        import hashlib
        sha = hashlib.sha256((plan_dir / f"{name}.safetensors").read_bytes()).hexdigest()
        heads, chans = prefix_counts(plan)
        m = plan.meta
        ladder["variants"].append({
            "name": name, "sha256": sha, "ratio": plan.ratio, "achieved_ratio": m["achieved_ratio"],
            "prunable_kept": m["prunable_kept"], "channels_added_by_rounding": m.get("channels_added", 0),
            "channels_removed_by_rounding": m.get("channels_removed", 0),
            "heads_per_layer": heads, "channels_per_layer": chans,
            "min_heads": min(heads), "min_channels": min(chans)})
        log.info("%s: achieved ratio %.4f (requested %.2f), rounding +%d / -%d channels, min heads %d, min channels %d",
                 name, m["achieved_ratio"], plan.ratio, m.get("channels_added", 0), m.get("channels_removed", 0),
                 min(heads), min(chans))
        tol = float(cfg.get("ratio_tolerance", 0.01))
        if abs(m["achieved_ratio"] - plan.ratio) > tol:
            log.error("%s: achieved ratio off by more than %.3f", name, tol)
            ladder["status"] = "ratio_out_of_tolerance"
    ladder.setdefault("status", "ok")
    run.write_json("ladder.json", ladder)

    export = get_dotted(cfg, "paths.plans_export")
    if export:
        Path(export).mkdir(parents=True, exist_ok=True)
        for f in plan_dir.glob("*.safetensors"):
            shutil.copy2(f, Path(export) / f.name)
        log.info("plans copied to %s", export)
    log.info("done: %s", run.dir)
    close_logger(log)
    return 0 if ladder["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
