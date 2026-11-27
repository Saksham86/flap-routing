"""Tests for the Jetson power sampler helpers on fake sysfs trees (no Jetson needed)."""
import math
import sys

import pytest

from qacr.profiling.jetson_power import cpu_state, discover_rails, energy_j, input_rail


def _w(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


@pytest.mark.skipif(sys.platform == "win32", reason="the JetPack 4 sysfs path contains ':' (iio:device0)")
def test_discover_jetpack4_rails(tmp_path):
    d = tmp_path / "bus/i2c/drivers/ina3221x/6-0040/iio:device0"
    for i, (name, mw) in enumerate((("POM_5V_IN", 3500), ("POM_5V_GPU", 200), ("POM_5V_CPU", 1800))):
        _w(d / f"rail_name_{i}", name + "\n")
        _w(d / f"in_power{i}_input", f"{mw}\n")
    rails = discover_rails(str(tmp_path))
    assert [r.name for r in rails] == ["POM_5V_IN", "POM_5V_GPU", "POM_5V_CPU"]
    r = input_rail(rails)
    assert r.name == "POM_5V_IN" and r.read_mw() == 3500.0


def test_discover_jetpack6_rails(tmp_path):
    d = tmp_path / "bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon3"
    _w(d / "in1_label", "VDD_IN\n")
    _w(d / "in1_input", "5000\n")      # mV
    _w(d / "curr1_input", "1200\n")    # mA
    rails = discover_rails(str(tmp_path))
    r = input_rail(rails)
    assert r.name == "VDD_IN" and math.isclose(r.read_mw(), 6000.0)


def test_energy_trapezoid_and_clipping():
    # constant 2 W from t=0..10 s sampled every second, then 4 W
    samples = [(float(t), {"R": 2000.0 if t <= 10 else 4000.0}) for t in range(0, 21)]
    e = energy_j(samples, "R", 2.0, 8.0)
    assert math.isclose(e["joules"], 12.0) and math.isclose(e["mean_w"], 2.0)
    e2 = energy_j(samples, "R", 9.5, 10.5)       # window straddles the step (linear interpolation 10..11)
    assert 2.0 < e2["mean_w"] < 4.0
    assert math.isnan(energy_j(samples, "missing", 0, 1)["joules"])


def test_cpu_state_locked(tmp_path):
    for c in range(2):
        d = tmp_path / f"devices/system/cpu/cpu{c}/cpufreq"
        _w(d / "scaling_governor", "schedutil\n")
        _w(d / "scaling_min_freq", "1479000\n")
        _w(d / "scaling_max_freq", "1479000\n")
        _w(d / "scaling_cur_freq", "1479000\n")
    _w(tmp_path / "class/thermal/thermal_zone0/type", "CPU-therm\n")
    _w(tmp_path / "class/thermal/thermal_zone0/temp", "41500\n")
    s = cpu_state(str(tmp_path))
    assert s["clocks_locked"] and s["thermal_c"]["CPU-therm"] == 41.5
    _w(tmp_path / "devices/system/cpu/cpu1/cpufreq/scaling_min_freq", "102000\n")
    assert not cpu_state(str(tmp_path))["clocks_locked"]
