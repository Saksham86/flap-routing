"""Jetson board power from the on-module INA3221 monitor (sysfs), sampled in a background thread.

Standard library only (runs in the minimal measurement container on the Nano).

Rails:
  * Jetson Nano (JetPack 4, L4T 32.x): /sys/bus/i2c/drivers/ina3221x/<bus>/iio:device*/rail_name_<i> with
    in_power<i>_input in mW. Total module input = rail "POM_5V_IN".
  * Jetson Orin (JetPack 5/6): /sys/bus/i2c/drivers/ina3221/<bus>/hwmon/hwmon*/in<i>_label with in<i>_input (mV)
    and curr<i>_input (mA). Total module input = "VDD_IN".
The total-input rail is what energy per query is integrated from (module power; the carrier board's own draw is
not included). Idle power is measured separately and reported; net energy = gross - idle x duration.
"""
from __future__ import annotations

import glob
import os
import threading
import time
from dataclasses import dataclass, field

INPUT_RAILS = ("POM_5V_IN", "VDD_IN")


@dataclass
class Rail:
    name: str
    kind: str                 # "power_mw" (JetPack 4) or "volt_curr" (JetPack 5/6)
    paths: tuple[str, ...]    # (power,) or (voltage, current)

    def read_mw(self) -> float:
        if self.kind == "power_mw":
            return float(_read(self.paths[0]))
        return float(_read(self.paths[0])) * float(_read(self.paths[1])) / 1000.0


def _read(path: str) -> str:
    with open(path) as f:
        return f.read().strip()


def discover_rails(root: str = "/sys") -> list[Rail]:
    rails: list[Rail] = []
    for d in sorted(glob.glob(os.path.join(root, "bus/i2c/drivers/ina3221x/*/iio:device*"))):
        for rn in sorted(glob.glob(os.path.join(d, "rail_name_*"))):
            i = rn.rsplit("_", 1)[1]
            p = os.path.join(d, f"in_power{i}_input")
            if os.path.exists(p):
                rails.append(Rail(_read(rn), "power_mw", (p,)))
    for d in sorted(glob.glob(os.path.join(root, "bus/i2c/drivers/ina3221/*/hwmon/hwmon*"))):
        for lab in sorted(glob.glob(os.path.join(d, "in*_label"))):
            i = os.path.basename(lab)[2:-len("_label")]
            v, c = os.path.join(d, f"in{i}_input"), os.path.join(d, f"curr{i}_input")
            if os.path.exists(v) and os.path.exists(c):
                rails.append(Rail(_read(lab), "volt_curr", (v, c)))
    return rails


def input_rail(rails: list[Rail]) -> Rail | None:
    for name in INPUT_RAILS:
        for r in rails:
            if r.name == name:
                return r
    return None


@dataclass
class PowerSampler:
    """Samples every rail every ``interval_s`` seconds: rows (unix_time, {rail: mW})."""
    rails: list[Rail]
    interval_s: float = 0.02
    samples: list[tuple[float, dict]] = field(default_factory=list)
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None

    def start(self) -> "PowerSampler":
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        nxt = time.time()
        while not self._stop.is_set():
            t = time.time()
            row = {}
            for r in self.rails:
                try:
                    row[r.name] = r.read_mw()
                except OSError:
                    row[r.name] = float("nan")
            self.samples.append((t, row))
            nxt += self.interval_s
            time.sleep(max(0.0, nxt - time.time()))

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


def energy_j(samples: list[tuple[float, dict]], rail: str, t0: float, t1: float) -> dict:
    """Trapezoidal energy of ``rail`` over [t0, t1] (samples clipped/interpolated at the edges)."""
    pts = [(t, row[rail]) for t, row in samples if rail in row and row[rail] == row[rail]]
    if len(pts) < 2 or t1 <= t0:
        return {"joules": float("nan"), "mean_w": float("nan"), "n_samples": 0}

    def at(t: float) -> float:
        for (ta, pa), (tb, pb) in zip(pts, pts[1:]):
            if ta <= t <= tb:
                return pa if tb == ta else pa + (pb - pa) * (t - ta) / (tb - ta)
        return pts[0][1] if t < pts[0][0] else pts[-1][1]

    inside = [(t, p) for t, p in pts if t0 < t < t1]
    seg = [(t0, at(t0))] + inside + [(t1, at(t1))]
    mj = sum((tb - ta) * (pa + pb) / 2.0 for (ta, pa), (tb, pb) in zip(seg, seg[1:]))
    return {"joules": mj / 1000.0, "mean_w": mj / 1000.0 / (t1 - t0), "n_samples": len(inside)}


def cpu_state(root: str = "/sys") -> dict:
    """Clock and thermal state, recorded before and after each measurement (Jetson counterpart of the turbo check)."""
    out: dict = {"cpus": {}, "thermal_c": {}}
    for d in sorted(glob.glob(os.path.join(root, "devices/system/cpu/cpu[0-9]*/cpufreq"))):
        cpu = d.split(os.sep)[-2]
        row = {}
        for k in ("scaling_governor", "scaling_cur_freq", "scaling_min_freq", "scaling_max_freq", "cpuinfo_max_freq"):
            p = os.path.join(d, k)
            if os.path.exists(p):
                try:
                    v = _read(p)
                    row[k] = int(v) if v.isdigit() else v
                except OSError:
                    pass
        out["cpus"][cpu] = row
    for z in sorted(glob.glob(os.path.join(root, "class/thermal/thermal_zone*"))):
        try:
            out["thermal_c"][_read(os.path.join(z, "type"))] = int(_read(os.path.join(z, "temp"))) / 1000.0
        except (OSError, ValueError):
            pass
    out["clocks_locked"] = bool(out["cpus"]) and all(
        r.get("scaling_min_freq") is not None and r.get("scaling_min_freq") == r.get("scaling_max_freq")
        for r in out["cpus"].values())
    return out


def meminfo() -> dict:
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                if k in ("MemTotal", "MemAvailable", "MemFree", "Cached", "SwapTotal", "SwapFree"):
                    out[k + "_kb"] = int(v.split()[0])
    except OSError:
        pass
    return out


def drop_page_cache() -> bool:
    """Drop the Linux page cache (needs root; the container runs --privileged). Used for cold model loads."""
    try:
        getattr(os, "sync", lambda: None)()   # Linux; absent on Windows (laptop dry runs)
        with open("/proc/sys/vm/drop_caches", "w") as f:
            f.write("3\n")
        return True
    except OSError:
        return False
