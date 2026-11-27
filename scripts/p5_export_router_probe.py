"""P5 (CPU, laptop): files for measuring router overhead on the Jetson's CPU (session step ``router``).

The token-embedding router (P3b feature set ``token_embedding``) needs, per query: tokenisation, a gather of the served
model's input-embedding rows, their mean, L2 normalisation, PCA to 128 dims, handcrafted features, and a linear head
(paired_prior/paired_hier: a task classifier + ridge residual, one score per variant). The cost does not depend on the
weight values, so the probe uses the real tokenizer and embedding table with random PCA/head weights of the real shapes.

Output: <models_dir>/router_probe/{tokenizer.json, embed_f16.npy, queries.json}
  queries.json: the router input text (context + question + options, qacr.router.features.query_text) and option
  counts of the questions in nano_live.jsonl.

Usage: python scripts/p5_export_router_probe.py --config configs/p5_export_router_probe.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qacr.common.config import load_config  # noqa: E402
from qacr.common.logging_utils import close_logger, get_logger  # noqa: E402
from qacr.common.run import start_run  # noqa: E402
from qacr.router.features import query_text  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], dest="overrides")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    run = start_run(cfg, argv=sys.argv)
    log = get_logger("p5_router_probe", run.path("run.log"))

    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    models = Path(cfg["models_dir"]) if Path(cfg["models_dir"]).is_absolute() else REPO / cfg["models_dir"]
    out = models / "router_probe"
    out.mkdir(parents=True, exist_ok=True)
    tok_path = hf_hub_download(cfg["model"], "tokenizer.json")
    (out / "tokenizer.json").write_bytes(Path(tok_path).read_bytes())
    st = hf_hub_download(cfg["model"], "model.safetensors")
    with safe_open(st, framework="pt") as f:
        table = f.get_tensor("model.embed_tokens.weight").float().numpy().astype(np.float16)
    np.save(out / "embed_f16.npy", table)
    ids = [json.loads(x)["id"] for x in (models / cfg["live_queries_file"]).read_text().splitlines() if x.strip()]
    pool = pd.read_parquet(REPO / cfg["pool_path"]).set_index("query_id").loc[ids].reset_index()
    texts = query_text(pool)
    (out / "queries.json").write_text(json.dumps({"ids": ids, "texts": texts,
                                                  "n_choices": [int(x) for x in pool["n_choices"].fillna(0)]}))
    log.info("router probe files in %s: embedding %s, %d queries", out, table.shape, len(ids))
    run.write_json("probe.json", {"dir": str(out), "embedding_shape": list(table.shape), "n_queries": len(ids)})
    close_logger(log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
