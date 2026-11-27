"""Tests for the Nano session driver's pure parts and the GGUF slicing helpers (no llama.cpp, no Jetson)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_schedule_forward_reverse():
    s = _load("p5_nano_session")
    assert s.schedule(["a", "b", "c"], 3) == [(0, "a"), (0, "b"), (0, "c"), (1, "c"), (1, "b"), (1, "a"),
                                              (2, "a"), (2, "b"), (2, "c")]


def test_finished_requires_clean_end(tmp_path):
    s = _load("p5_nano_session")
    f = tmp_path / "x.jsonl"
    assert not s.finished(f)
    f.write_text(json.dumps({"kind": "meta"}) + "\n")
    assert not s.finished(f)
    f.write_text(json.dumps({"kind": "meta"}) + "\n" + json.dumps({"kind": "end", "rc": 1}) + "\n")
    assert not s.finished(f)
    f.write_text(json.dumps({"kind": "meta"}) + "\n" + json.dumps({"kind": "end", "rc": 0}) + "\n")
    assert s.finished(f)


def test_q8_column_slice_keeps_whole_blocks():
    pytest.importorskip("numpy")
    from qacr.runtime.gguf_export import Q8_0_BLOCK_BYTES, _layer_of, _q8_cols
    rows, cols = 3, 128
    data = np.arange(rows * (cols // 32) * Q8_0_BLOCK_BYTES, dtype=np.uint32).astype(np.uint8).reshape(rows, -1)
    out = _q8_cols(data, 64)
    assert out.shape == (rows, 2 * Q8_0_BLOCK_BYTES)
    assert np.array_equal(out, data[:, : 2 * Q8_0_BLOCK_BYTES]) and out.flags["C_CONTIGUOUS"]
    with pytest.raises(ValueError):
        _q8_cols(data, 48)
    assert _layer_of("blk.12.ffn_down.weight") == 12 and _layer_of("token_embd.weight") is None


def test_encode_pair_moves_trailing_space():
    mod = _load("p5_export_queries")

    class Tok:
        """Character-level stand-in: every character is one token."""
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text]}

    ctx, cont = mod.encode_pair(Tok(), "Question: 2+2? Answer: ", "4")
    assert ctx == [ord(c) for c in "Question: 2+2? Answer:"] and cont == [ord(" "), ord("4")]
