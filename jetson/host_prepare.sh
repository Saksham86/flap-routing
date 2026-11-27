#!/usr/bin/env bash
# Run on the Jetson HOST (not in the container), with sudo, before every measurement session:
#   sudo bash jetson/host_prepare.sh
# Fixes the measurement conditions (power mode, locked clocks, fan) and records them in jetson/host_state.json,
# which the session driver copies into its run directory (it refuses to start without it).
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${NVP_MODE:-0}"            # Jetson Nano: mode 0 = MAXN (10 W), mode 1 = 5 W. Keep the same mode for every run.

model=$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || echo unknown)
echo "board: $model"
nvpmodel -m "$MODE"
jetson_clocks                     # pin CPU/GPU/EMC clocks at the mode's maximum (resets on reboot)
jetson_clocks --fan 2>/dev/null || true
sleep 2

python3 - "$MODE" <<'PY'
import glob, json, os, subprocess, sys, time
def rd(p):
    try:
        return open(p).read().strip().replace("\x00", "")
    except OSError:
        return None
def sh(c):
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:
        return "error: %s" % e
cpus = {}
for d in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq")):
    cpus[d.split("/")[-2]] = {k: rd(os.path.join(d, k)) for k in ("scaling_governor", "scaling_min_freq", "scaling_max_freq", "scaling_cur_freq")}
state = {
    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    "board": rd("/proc/device-tree/model"),
    "l4t": rd("/etc/nv_tegra_release"),
    "nvpmodel_requested": int(sys.argv[1]),
    "nvpmodel_query": sh("nvpmodel -q"),
    "jetson_clocks_show": sh("jetson_clocks --show"),
    "cpus": cpus,
    "clocks_locked": all(c["scaling_min_freq"] == c["scaling_max_freq"] for c in cpus.values()) if cpus else False,
    "default_target": sh("systemctl get-default"),
    "swap": sh("swapon --show"),
    "meminfo": sh("grep -E 'MemTotal|MemAvailable|SwapTotal' /proc/meminfo"),
    "docker": sh("docker --version"),
    "storage": sh("df -h / /home /media/* 2>/dev/null; lsblk -d -o NAME,SIZE,TYPE,MODEL,ROTA"),   # where the model files are read from (swap cost)
    "uname": sh("uname -a"),
}
json.dump(state, open("jetson/host_state.json", "w"), indent=2)
print(json.dumps({k: state[k] for k in ("board", "nvpmodel_requested", "clocks_locked", "default_target")}, indent=2))
if not state["clocks_locked"]:
    sys.exit("clocks are not locked; check `sudo jetson_clocks --show`")
PY
chmod a+r jetson/host_state.json
echo "host prepared. Next: bash jetson/run.sh <steps>"
