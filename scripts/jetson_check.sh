#!/usr/bin/env bash
# Jetson device check for the thesis: which module, software stack, memory, power rails and power mode.
# Read-only: it changes nothing on the device.
#
# Usage (on the Jetson):  bash jetson_check.sh 2>&1 | tee jetson_check.txt
# Then copy jetson_check.txt back to the laptop (or paste its contents into the chat).
set -u
sec() { printf '\n== %s ==\n' "$1"; }

sec "board"
tr -d '\0' < /proc/device-tree/model 2>/dev/null || echo "no /proc/device-tree/model"
echo
tr -d '\0' < /proc/device-tree/compatible 2>/dev/null; echo

sec "L4T / JetPack"
cat /etc/nv_tegra_release 2>/dev/null || echo "no /etc/nv_tegra_release"
dpkg-query -W -f='${Package} ${Version}\n' nvidia-l4t-core nvidia-jetpack 2>/dev/null || true

sec "OS / kernel"
(lsb_release -ds 2>/dev/null || head -2 /etc/os-release); uname -rm

sec "CPU"
nproc; lscpu 2>/dev/null | grep -E "Model name|CPU max MHz|CPU min MHz" || true

sec "memory"
free -h
swapon --show 2>/dev/null || true

sec "disk"
df -h / "$HOME" 2>/dev/null | awk '!seen[$0]++'
lsblk -d -o NAME,SIZE,TYPE,MODEL 2>/dev/null || true

sec "python / git"
python3 --version 2>&1
python3 -m pip --version 2>/dev/null || echo "pip missing  (sudo apt install python3-pip)"
python3 -c "import venv, ensurepip" 2>/dev/null && echo "venv ok" || echo "venv missing (sudo apt install python3-venv)"
git --version 2>/dev/null || echo "git missing  (sudo apt install git)"

sec "CUDA"
ls -d /usr/local/cuda* 2>/dev/null || echo "no /usr/local/cuda*"
/usr/local/cuda/bin/nvcc --version 2>/dev/null | tail -1 || true
python3 -c "import torch; print('system torch', torch.__version__, 'cuda', torch.cuda.is_available())" 2>&1 | tail -1

sec "power mode"
nvpmodel -q 2>/dev/null || echo "nvpmodel -q failed without sudo: also run  sudo nvpmodel -q"
for f in /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq; do
  [ -r "$f" ] && echo "$f: $(cat "$f")"
done

sec "power rails (INA3221)"
found=0
for d in /sys/bus/i2c/drivers/ina3221*/*/hwmon/hwmon*; do          # JetPack 5/6 (Orin)
  [ -d "$d" ] || continue; found=1
  for l in "$d"/in*_label; do
    [ -r "$l" ] || continue
    n=${l##*/in}; n=${n%_label}
    echo "$d  $(cat "$l"): $(cat "$d/in${n}_input" 2>/dev/null) mV, $(cat "$d/curr${n}_input" 2>/dev/null) mA"
  done
done
for d in /sys/bus/i2c/drivers/ina3221x/*/iio:device*; do           # JetPack 4 (original Nano)
  [ -d "$d" ] || continue; found=1
  for r in "$d"/rail_name_*; do
    [ -r "$r" ] || continue
    i=${r##*_}
    echo "$d  $(cat "$r"): $(cat "$d/in_power${i}_input" 2>/dev/null) mW"
  done
done
[ "$found" = 1 ] || echo "no INA3221 power monitor found in sysfs"

sec "temperatures"
for z in /sys/class/thermal/thermal_zone*; do
  [ -r "$z/temp" ] && echo "$(cat "$z/type"): $(( $(cat "$z/temp") / 1000 )) C"
done

sec "fan"
for f in /sys/class/hwmon/hwmon*/pwm1 /sys/devices/pwm-fan/target_pwm; do
  [ -r "$f" ] && echo "$f: $(cat "$f")"
done

sec "desktop / services"
systemctl get-default 2>/dev/null || true

sec "internet (Hugging Face)"
python3 - <<'EOF'
import urllib.request
try:
    print("huggingface.co:", urllib.request.urlopen("https://huggingface.co", timeout=10).status)
except Exception as e:
    print("no access:", e)
EOF
echo
echo "done"
