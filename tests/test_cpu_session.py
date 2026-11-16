import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("p1_cpu_session", REPO / "scripts" / "p1_cpu_session.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_schedule_alternates_so_v0_is_first_and_last():
    s = _mod().schedule(["v0", "a", "b"], 2)
    assert s == [(0, "v0"), (0, "a"), (0, "b"), (1, "b"), (1, "a"), (1, "v0")]


def _p(pre32, dec):
    return {"prefill": {"32": {"median_ms": pre32}}, "generate": {"decode_ms_per_tok": dec}, "n_params": 1}


def test_merge_takes_medians_and_flags_drift():
    merged, drift = _mod().merge({"v0": [_p(100, 400), _p(104, 410)], "a": [_p(50, 200), _p(80, 205)]}, 0.10)
    assert merged["v0"]["prefill"]["32"]["median_ms"] == pytest.approx(102)
    assert merged["v0"]["generate"]["decode_ms_per_tok"] == pytest.approx(405)
    assert drift["v0"]["within_tolerance"] and not drift["a"]["within_tolerance"]
    assert drift["a"]["relative_spread"]["prefill_32"] == pytest.approx(30 / 65)
