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


def test_main_reserves_each_round_dir_before_launching_the_profiler(tmp_path, monkeypatch):
    """Regression: p1_profile is called with a fixed --run-id, which start_run only accepts for an existing dir."""
    import json
    import yaml
    m = _mod()
    cfg = {"phase": "p1", "run_name": "cpu_session", "seed": 0, "paths": {"results_root": str(tmp_path)},
           "profile_config": "configs/p1_profile_cpu.yaml", "plans_dir": "plans", "variants": ["v0", "a"], "rounds": 2,
           "require_ac_power": True, "drift_tolerance": 0.5,
           "profile": {"prompt_lens": [32], "gen_tokens": 4, "warmup": 0, "reps": 1}}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    seen = []

    class Done:
        returncode = 0

    real_run = m.subprocess.run

    def fake_run(cmd, cwd=None, **kw):
        if not any(str(c).endswith("p1_profile.py") for c in cmd):   # git, pip freeze, ...
            return real_run(cmd, cwd=cwd, **kw)
        run_id = cmd[cmd.index("--run-id") + 1]
        variant = json.loads(cmd[cmd.index("--run-id") + 3].split("=", 1)[1])[0]
        root = next(c.split("=", 1)[1] for c in cmd if c.startswith("paths.results_root="))
        out = Path(root) / "p1" / run_id
        assert out.is_dir() and not any(out.iterdir()), "round dir must exist and be empty before p1_profile starts"
        seen.append(run_id)
        (out / "profiles.json").write_text(json.dumps({variant: _p(100, 400)}))
        return Done()

    sleeps = []
    monkeypatch.setattr(m.subprocess, "run", fake_run)
    monkeypatch.setattr(m.time, "sleep", sleeps.append)
    monkeypatch.setattr(m, "max_processor_state", lambda: 99)
    cfg.update(require_turbo_off=True, cooldown_s=5)
    path.write_text(yaml.safe_dump(cfg))
    assert m.main(["--config", str(path)]) == 0
    assert seen == ["r0_v0", "r0_a", "r1_a", "r1_v0"]
    assert sleeps == [5.0, 5.0, 5.0]                      # a cool-down before every measurement except the first

    monkeypatch.setattr(m, "max_processor_state", lambda: 100)   # turbo on -> refuse before measuring anything
    seen.clear()
    assert m.main(["--config", str(path)]) == 4 and seen == []


def test_parse_max_processor_state():
    out = ("    Power Setting GUID: bc5038f7-...  (Maximum processor state)\n"
           "    Current AC Power Setting Index: 0x00000063\n    Current DC Power Setting Index: 0x00000064\n")
    assert _mod().parse_max_processor_state(out) == 99
    assert _mod().parse_max_processor_state("nothing here") is None


def _p(pre32, dec):
    return {"prefill": {"32": {"median_ms": pre32}}, "generate": {"decode_ms_per_tok": dec}, "n_params": 1}


def test_merge_takes_medians_and_flags_drift():
    merged, drift = _mod().merge({"v0": [_p(100, 400), _p(104, 410)], "a": [_p(50, 200), _p(80, 205)]}, 0.10)
    assert merged["v0"]["prefill"]["32"]["median_ms"] == pytest.approx(102)
    assert merged["v0"]["generate"]["decode_ms_per_tok"] == pytest.approx(405)
    assert drift["v0"]["within_tolerance"] and not drift["a"]["within_tolerance"]
    assert drift["a"]["relative_spread"]["prefill_32"] == pytest.approx(30 / 65)
