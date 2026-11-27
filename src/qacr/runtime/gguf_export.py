"""GGUF export of the nested FLAP ladder for llama.cpp (+ third_party/llama.cpp/qacr-nested.patch).

Pipeline (all on the laptop, CPU):
  1. ``save_permuted_checkpoint``: base model with every layer's heads and MLP channels reordered by FLAP importance
     (qacr.pruning.nested.permute_model; the function is unchanged), saved as an HF checkpoint.
  2. llama.cpp's own converter (convert_hf_to_gguf.py) turns it into a ``llama`` GGUF (Q8_0, or F16 for checks).
     The converter reorders rows *within* each head for RoPE; head blocks stay in place, so prefixes stay prefixes.
  3. ``write_nested``: the same GGUF plus the variant table (``qacr.nested.*`` keys) and per-variant compensation
     biases ``blk.<i>.attn_output.bias_qacr<v>`` / ``blk.<i>.ffn_down.bias_qacr<v>``. One weight set, all variants.
  4. ``write_pruned``: a stand-alone ``deci`` GGUF per variant (per-layer head/FFN counts + biases), whose weights are
     byte-for-byte the prefix slices of the nested file (Q8_0 blocks are independent, and every sliced width is a
     multiple of 32). Used for deployment modes B/C (separate files) and for the nested-runtime acceptance check.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

QK8_0 = 32           # Q8_0: 32 values per block
Q8_0_BLOCK_BYTES = 34  # fp16 scale + 32 int8


def import_gguf(gguf_py_dir: str | Path):
    """Import gguf-py from the pinned llama.cpp source tree (same version as the runtime)."""
    p = str(Path(gguf_py_dir).resolve())
    if p not in sys.path:
        sys.path.insert(0, p)
    import gguf  # noqa: PLC0415
    return gguf


def save_permuted_checkpoint(base_id: str, revision: str | None, head_order, chan_order, out_dir: Path,
                             dtype: str = "float32") -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from qacr.pruning.nested import permute_model
    dt = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    model = AutoModelForCausalLM.from_pretrained(base_id, revision=revision, dtype=dt).eval()
    permute_model(model, head_order, chan_order)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(base_id, revision=revision).save_pretrained(out_dir)


def convert(hf_dir: Path, outfile: Path, outtype: str, llama_src: Path, log=print) -> None:
    cmd = [sys.executable, str(llama_src / "convert_hf_to_gguf.py"), str(hf_dir), "--outfile", str(outfile),
           "--outtype", outtype]
    log("running: " + " ".join(cmd))
    env = None
    gguf_py = str((llama_src / "gguf-py").resolve())
    import os
    env = {**os.environ, "PYTHONPATH": gguf_py + os.pathsep + os.environ.get("PYTHONPATH", "")}
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"convert_hf_to_gguf failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")


# ---------------------------------------------------------------------------------------------------------
# GGUF rewriting
# ---------------------------------------------------------------------------------------------------------
def _copy_fields(gguf, reader, writer, rename_prefix: tuple[str, str] | None = None, drop: set[str] = frozenset()):
    for field in reader.fields.values():
        name = field.name
        if name == gguf.Keys.General.ARCHITECTURE or name.startswith("GGUF.") or name in drop:
            continue
        if rename_prefix and name.startswith(rename_prefix[0]):
            name = rename_prefix[1] + name[len(rename_prefix[0]):]
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(name, field.contents(), val_type, sub_type=sub_type)


def _q8_cols(data: np.ndarray, n_cols: int) -> np.ndarray:
    """First n_cols values of every row of a Q8_0 tensor (byte view [rows, row_bytes])."""
    if n_cols % QK8_0:
        raise ValueError(f"Q8_0 column slice of {n_cols} is not a multiple of {QK8_0}")
    return np.ascontiguousarray(data[:, : (n_cols // QK8_0) * Q8_0_BLOCK_BYTES])


def _slice_cols(gguf, t, n_cols: int) -> np.ndarray:
    if t.tensor_type == gguf.GGMLQuantizationType.Q8_0:
        return _q8_cols(t.data, n_cols)
    if t.tensor_type in (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32):
        return np.ascontiguousarray(t.data[:, :n_cols])
    raise ValueError(f"unsupported tensor type {t.tensor_type!r} for {t.name}")


def _layer_of(name: str) -> int | None:
    parts = name.split(".")
    return int(parts[1]) if parts[0] == "blk" else None


def write_nested(gguf_py_dir, base_gguf: Path, out: Path, variants: list[dict], log=print) -> dict:
    """variants: [{"name", "heads": [L], "chans": [L], "attn_bias": array [L, hidden], "mlp_bias": array [L, hidden]}]
    for variants 1..V-1 (variant 0, the full model, is implicit)."""
    gguf = import_gguf(gguf_py_dir)
    reader = gguf.GGUFReader(str(base_gguf))
    arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
    if arch != "llama":
        raise ValueError(f"expected a llama GGUF, got {arch}")
    L = int(reader.fields["llama.block_count"].contents())
    n_head = int(reader.fields["llama.attention.head_count"].contents())
    n_ff = int(reader.fields["llama.feed_forward_length"].contents())
    hidden = int(reader.fields["llama.embedding_length"].contents())
    nv = len(variants) + 1
    heads = [n_head] * L + [h for v in variants for h in v["heads"]]
    chans = [n_ff] * L + [c for v in variants for c in v["chans"]]

    writer = gguf.GGUFWriter(str(out), arch="llama")
    _copy_fields(gguf, reader, writer)
    writer.add_uint32("qacr.nested.n_variants", nv)
    writer.add_array("qacr.nested.n_head", np.asarray(heads, dtype=np.int32).tolist())
    writer.add_array("qacr.nested.n_ff", np.asarray(chans, dtype=np.int32).tolist())
    writer.add_array("qacr.nested.names", ["full"] + [v["name"] for v in variants])
    # add_array infers the element type from Python ints as INT32 in gguf-py; checked in tests

    extra = []
    for k, v in enumerate(variants, start=1):
        for i in range(L):
            extra.append((f"blk.{i}.attn_output.bias_qacr{k}", np.asarray(v["attn_bias"][i], dtype=np.float32)))
            extra.append((f"blk.{i}.ffn_down.bias_qacr{k}", np.asarray(v["mlp_bias"][i], dtype=np.float32)))
    for name, arr in extra:
        if arr.shape != (hidden,):
            raise ValueError(f"{name}: shape {arr.shape} != ({hidden},)")

    for t in reader.tensors:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    for name, arr in extra:
        writer.add_tensor_info(name, arr.shape, arr.dtype, arr.nbytes, gguf.GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t in reader.tensors:
        writer.write_tensor_data(t.data, tensor_endianess=reader.endianess)
    for _, arr in extra:
        writer.write_tensor_data(arr)
    writer.close()
    log(f"nested GGUF written: {out} ({nv} variants)")
    return {"n_variants": nv, "n_layer": L, "n_head": heads, "n_ff": chans}


def write_pruned(gguf_py_dir, base_gguf: Path, out: Path, heads: list[int], chans: list[int], attn_bias, mlp_bias,
                 log=print) -> None:
    """Stand-alone pruned variant as a ``deci`` GGUF (per-layer widths), sliced from the permuted base GGUF."""
    gguf = import_gguf(gguf_py_dir)
    reader = gguf.GGUFReader(str(base_gguf))
    L = int(reader.fields["llama.block_count"].contents())
    head_dim = int(reader.fields["llama.embedding_length"].contents()) // int(reader.fields["llama.attention.head_count"].contents())
    drop = {"llama.attention.head_count", "llama.attention.head_count_kv", "llama.feed_forward_length"}
    writer = gguf.GGUFWriter(str(out), arch="deci")
    _copy_fields(gguf, reader, writer, rename_prefix=("llama.", "deci."), drop=drop)
    writer.add_array("deci.attention.head_count", [int(h) for h in heads])
    writer.add_array("deci.attention.head_count_kv", [int(h) for h in heads])
    writer.add_array("deci.feed_forward_length", [int(c) for c in chans])

    tensors = []
    for t in reader.tensors:
        i = _layer_of(t.name)
        data = t.data
        if i is not None:
            q = heads[i] * head_dim
            f = chans[i]
            kind = t.name.split(".", 2)[2]
            if kind in ("attn_q.weight", "attn_k.weight", "attn_v.weight"):
                data = np.ascontiguousarray(data[:q])
            elif kind in ("ffn_gate.weight", "ffn_up.weight"):
                data = np.ascontiguousarray(data[:f])
            elif kind == "attn_output.weight":
                data = _slice_cols(gguf, t, q)
            elif kind == "ffn_down.weight":
                data = _slice_cols(gguf, t, f)
        tensors.append((t.name, data, t.tensor_type))
    for i in range(L):
        tensors.append((f"blk.{i}.attn_output.bias", np.asarray(attn_bias[i], dtype=np.float32), gguf.GGMLQuantizationType.F32))
        tensors.append((f"blk.{i}.ffn_down.bias", np.asarray(mlp_bias[i], dtype=np.float32), gguf.GGMLQuantizationType.F32))
    for name, data, tt in tensors:
        writer.add_tensor_info(name, data.shape, data.dtype, data.nbytes, tt)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for _, data, _ in tensors:
        writer.write_tensor_data(data, tensor_endianess=reader.endianess)
    writer.close()
    log(f"pruned GGUF written: {out}")
