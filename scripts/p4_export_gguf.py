"""P4 (CPU, laptop): export the nested FLAP ladder to GGUF for llama.cpp on the Jetson Nano.

Inputs: a nested-ladder run (scripts/p1_nested_ladder.py: plans/ + order.safetensors), the base model, and the
pinned llama.cpp source (its converter and gguf-py; same tag as the runtime built on the Jetson).

Outputs (large files go to ``models_dir``, outside git; a manifest with sizes and SHA-256 goes into the run dir):
  <models_dir>/smollm2-1.7b-perm-<type>.gguf            permuted base model (llama arch), from llama.cpp's converter
  <models_dir>/smollm2-1.7b-nested-<type>.gguf          + variant table and per-variant biases (deployment mode A)
  <models_dir>/smollm2-1.7b-<variant>-<type>.gguf       stand-alone pruned variants, deci arch (modes B/C, checks)
for every type in ``outtypes`` (q8_0 is deployed; f16 is only for the numerical check on the laptop).

Usage: python scripts/p4_export_gguf.py --config configs/p4_export_gguf.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from qacr.common.config import load_config  # noqa: E402
from qacr.common.logging_utils import close_logger, get_logger  # noqa: E402
from qacr.common.run import start_run  # noqa: E402
from qacr.runtime.gguf_export import convert, save_permuted_checkpoint, write_nested, write_pruned  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], dest="overrides")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    run = start_run(cfg, run_id=args.run_id, argv=sys.argv)
    log = get_logger("p4_export", run.path("run.log"))

    from safetensors.torch import load_file

    from qacr.pruning.flap import PrunePlan
    from qacr.pruning.nested import check_prefix, prefix_counts

    ladder = REPO / cfg["ladder_run"]
    order = load_file(str(ladder / "order.safetensors"))
    head_order, chan_order = order["head_order"], order["chan_order"]
    plans = [PrunePlan.load(ladder / "plans" / f"{v}.safetensors") for v in cfg["variants"]]
    for p in plans:
        check_prefix(p.head_keep, p.chan_keep, head_order, chan_order)
    llama_src = REPO / cfg["llama_src"]
    gguf_py = llama_src / "gguf-py"
    models = Path(cfg["models_dir"]) if Path(cfg["models_dir"]).is_absolute() else REPO / cfg["models_dir"]
    models.mkdir(parents=True, exist_ok=True)
    stem = cfg.get("stem", "smollm2-1.7b")

    hf_dir = models / f"{stem}-perm-hf"
    if not (hf_dir / "config.json").exists():
        log.info("saving permuted HF checkpoint to %s", hf_dir)
        save_permuted_checkpoint(cfg["base"]["path"], cfg["base"].get("revision"), head_order, chan_order, hf_dir,
                                 dtype=cfg["base"].get("dtype", "bfloat16"))

    variants = []
    for name, p in zip(cfg["variants"], plans):
        heads, chans = prefix_counts(p)
        variants.append({"name": name, "heads": heads, "chans": chans,
                         "attn_bias": p.attn_bias.numpy(), "mlp_bias": p.mlp_bias.numpy()})

    manifest = {"ladder_run": cfg["ladder_run"], "llama_src": cfg["llama_src"], "variants": cfg["variants"], "files": {}}
    for outtype in cfg["outtypes"]:
        base = models / f"{stem}-perm-{outtype}.gguf"
        if not base.exists():
            convert(hf_dir, base, outtype, llama_src, log=log.info)
        nested = models / f"{stem}-nested-{outtype}.gguf"
        info = write_nested(gguf_py, base, nested, variants, log=log.info)
        files = [base, nested]
        for v in variants:
            out = models / f"{stem}-{v['name']}-{outtype}.gguf"
            write_pruned(gguf_py, base, out, v["heads"], v["chans"], v["attn_bias"], v["mlp_bias"], log=log.info)
            files.append(out)
        for f in files:
            manifest["files"][f.name] = {"bytes": f.stat().st_size, "sha256": sha256(f)}
            log.info("%s: %.3f GB", f.name, f.stat().st_size / 1e9)
        manifest[f"nested_{outtype}"] = {"n_variants": info["n_variants"], "names": ["full"] + cfg["variants"]}
    # per-variant table for the Nano session (model bytes, parameter counts)
    import json
    cfg_hf = json.loads((hf_dir / "config.json").read_text()) if (hf_dir / "config.json").exists() else None
    table = {}
    for name, p in [("full", None)] + list(zip(cfg["variants"], plans)):
        q8 = models / (f"{stem}-perm-q8_0.gguf" if name == "full" else f"{stem}-{name}-q8_0.gguf")
        entry = {"model_bytes": q8.stat().st_size if q8.exists() else None}
        if cfg_hf:
            hd = cfg_hf["hidden_size"] // cfg_hf["num_attention_heads"]
            L, H, I, D = cfg_hf["num_hidden_layers"], cfg_hf["num_attention_heads"], cfg_hf["intermediate_size"], cfg_hf["hidden_size"]
            heads = H * L if p is None else int(p.head_keep.sum())
            chans = I * L if p is None else int(p.chan_keep.sum())
            emb = cfg_hf["vocab_size"] * D
            entry["n_params"] = emb + heads * 4 * hd * D + chans * 3 * D + (2 * L + 1) * D + (0 if p is None else 2 * L * D)
        table[name] = entry
    (models / "ladder_table.json").write_text(json.dumps(table, indent=2))
    manifest["ladder_table"] = table
    run.write_json("manifest.json", manifest)
    if cfg.get("delete_hf_checkpoint", True):
        shutil.rmtree(hf_dir, ignore_errors=True)
    log.info("done: %s", run.dir)
    close_logger(log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
