# Jetson edge device: setup, measurements, results

_Written 2026-11-23, when the Waveshare Jetson kit arrived. **Superseded on 2026-11-27** by `notes/jetson_plan.md` (design) and `notes/jetson_runbook.md` (steps): the device runs llama.cpp on its CPU with the nested runtime, not PyTorch on the GPU._

## 0. What the Jetson is for
The Jetson **does not re-run the whole thesis**. Accuracy does not depend on the device: decoding is greedy and
deterministic, so the outcome matrix from Colab (which variant answers which question correctly) stays valid.
The routers are trained and evaluated by **offline replay** on the laptop, as before.

The Jetson supplies what only an edge device can supply:

| Measurement | Where it is used | Script |
|---|---|---|
| Latency per variant: prefill at 32–1024 tokens, decode ms/token, batch 1 | Jetson cost model for P3b/P5 (`profiles.Jetson`) | `p1_cpu_session.py`-style session (Jetson config, to be added) |
| Energy per query (J) from the board's INA3221 power monitor | Energy cost model, J/query | new energy backend (to be added; NVML does not exist on Jetson) |
| Memory: which deployment modes fit (A shared weights / B all resident / C swap) | D5 deployment table, edge-memory scenario | memory check (to be added) |
| Router overhead on the Jetson's ARM CPU | cost of routing, added to every query | overhead probe (to be added) |
| Live run of ~1k test queries through router + model | P4: live vs replay agreement on the device | P4 pipeline |

## 1. First: which Jetson is it? (decides everything else)
Waveshare sells kits with two very different modules under the "Jetson Nano" name:

| | **Jetson Orin Nano 8 GB** (incl. "Super") | Jetson Nano (original, 2019) / Orin Nano 4 GB |
|---|---|---|
| Memory (shared CPU+GPU) | 8 GB | 4 GB |
| Software | JetPack 6 (Ubuntu 22.04, Python 3.10, CUDA 12) | original Nano: JetPack 4.6 (Ubuntu 18.04, Python 3.6, CUDA 10.2) |
| Our stack (Python ≥ 3.10, torch ≥ 2.5, transformers 5.17) | installs (NVIDIA's torch wheels for JetPack 6) | original Nano: **does not install** (newest NVIDIA torch for JetPack 4 is 1.10 on Python 3.6) |
| Unpruned SmolLM2-1.7B, fp16 (≈ 3.4 GB of weights) | fits, with ≈ 2–3 GB to spare | **does not fit** (OS + CUDA take ≈ 1–1.5 GB) |
| Deployment mode A (one resident model, 3.4 GB) | fits | does not fit |
| Mode B (all four variants resident: 3.42 + 3.10 + 2.78 + 2.30 = 11.6 GB of fp16 weights, from the T4 profiles) | **does not fit**: this is exactly the edge-memory argument for mode A | does not fit |

How to tell: the label on the module under the heatsink ("Jetson Orin Nano" vs "Jetson Nano"), or run the check
script (step 3), whose first line prints the board model.

If it is an **original Jetson Nano (4 GB)**: the current pipeline cannot run on it, and the unpruned model does not
fit even with a different runtime unless it is quantised. That would change the thesis's design (base model or
quantisation), which needs a decision with the supervisor. Options then: borrow an Orin Nano / Orin NX from the lab
(preferred), or report the 4 GB board as a memory-budget scenario only (which variants fit at all).

## 2. Hardware and first boot (do this now)
1. **Power:** use the power supply that came with the kit (Orin Nano: 19 V barrel jack; original Nano: 5 V 4 A
   barrel jack with the J48 jumper fitted. A phone charger on micro-USB is not enough for model inference).
2. **Cooling:** heatsink and fan fitted. Measurements run for about an hour at full load.
3. **Storage:** at least 64 GB free (model ≈ 3.4 GB, Hugging Face cache, PyTorch ≈ 2 GB, results). An NVMe SSD
   is better than a microSD card if the kit has one.
4. **Network:** Ethernet cable to the router (simplest), or Wi-Fi.
5. **Boot:** connect monitor, keyboard and mouse. If it boots into Ubuntu and asks you to create a user, it is
   already flashed: create the user, finish setup, and skip to step 3.
   - If it does not boot (no OS): Orin Nano developer kit → write the JetPack 6.2 SD-card image from NVIDIA's
     "Jetson Orin Nano Developer Kit — Getting Started" page with balenaEtcher (works from Windows).
     A Waveshare board with a module but no SD slot → flash with NVIDIA SDK Manager from an Ubuntu 22.04 PC, or
     follow Waveshare's wiki page for that exact board. Tell me which case it is before flashing.
6. **Basic packages** (in a terminal on the Jetson):
   ```bash
   sudo apt update
   sudo apt install -y python3-pip python3-venv git openssh-server
   hostname -I        # note the IP address, for SSH from the laptop
   ```
7. **SSH from the laptop** (PowerShell on Windows): `ssh <user>@<jetson-ip>`. From then on the monitor is not needed.

## 3. Run the device check and send me the result
From the laptop, in the repo folder:
```powershell
scp scripts/jetson_check.sh <user>@<jetson-ip>:~/
ssh <user>@<jetson-ip> "bash ~/jetson_check.sh 2>&1 | tee ~/jetson_check.txt"
scp <user>@<jetson-ip>:~/jetson_check.txt .
```
Then paste `jetson_check.txt` in the chat (or say it is in the repo folder). The script is read-only.
It reports: module, JetPack/L4T version, memory, disk, Python, CUDA, power mode, the power-monitor rails
(names and paths differ between JetPack 4 and 6), temperatures, and whether Hugging Face is reachable.

## 4. What happens after the check (Orin Nano 8 GB path)
**On my side (laptop, tested locally before you run anything):**
- Jetson energy backend: reads total board input power (`VDD_IN`) from the INA3221 in sysfs every 20 ms and
  integrates it; idle power is measured and reported separately, as on the T4.
- Jetson power-state record (power mode, clocks, temperatures) in every run, the Jetson counterpart of the
  laptop's turbo/AC checks.
- Load the model directly onto the GPU (`device_map`), so the 3.4 GB of weights are never held twice in 8 GB of
  shared memory. Memory is the main risk on 8 GB: the T4 profiles record a peak of 6.48 GB for the unpruned
  model (5.45 GB for FLAP-35%), well above its 3.42 GB of weights. Before the Jetson run I find where that peak
  comes from (load path, longest prompt, logits) and keep the Jetson profile under the board's free memory.
- `configs/p1_profile_jetson.yaml` and `configs/p1_jetson_session.yaml`: fp16, CUDA, same prompt lengths as the
  laptop session (32–1024), more repetitions (the GPU is fast), three rounds with drift check.
- Memory check for deployment modes A/B/C, router-overhead probe on the ARM CPU.

**On the Jetson (you; exact commands follow once the check output is in):**
1. Fixed measurement conditions (Jetson's counterpart of "turbo off"):
   ```bash
   sudo nvpmodel -q --verbose           # list power modes; pick one and keep it for every run
   sudo nvpmodel -m <mode>              # e.g. the 15 W mode
   sudo jetson_clocks                   # lock clocks at that mode's maximum (no frequency scaling during timing)
   sudo jetson_clocks --fan             # fan at full speed
   sudo systemctl set-default multi-user.target && sudo reboot   # no desktop: frees ~1 GB of memory
   ```
   Undo the last one later with `sudo systemctl set-default graphical.target && sudo reboot`.
   `jetson_clocks` resets at reboot, so it is run again before each session.
2. Code: clone the repo on the Jetson (`git clone https://github.com/Saksham86/flap-routing.git`, branch with the
   Jetson support, which needs to be pushed first) and copy the pruning plans, which are not in git (2.3 MB):
   `scp -r results/p1/20261021-125817_flap_taskcal/plans <user>@<jetson-ip>:~/flap-routing/plans`.
3. Environment: `python3 -m venv .venv`, PyTorch from NVIDIA's Jetson wheel index for your JetPack version (not
   from PyPI, which has no CUDA build for Jetson), then `pip install -r requirements.txt`, then the test suite.
4. Smoke test (one variant, few reps, ~5 min), then the full session (~1 h, nothing else running, SSH session in
   `tmux` so a dropped connection does not kill it).

## 5. Getting the results back
On the Jetson the session writes `results/p1/<run_id>/` (profiles.json, drift.json, VALID.md/PRELIMINARY.md,
power/energy logs). Zip it there and copy it to the laptop's Thesis folder:
```bash
cd ~/flap-routing && zip -r ~/p1_jetson-session_<run_id>.zip results/p1/<run_id>
```
```powershell
scp <user>@<jetson-ip>:~/p1_jetson-session_<run_id>.zip "C:\All my stuff\Books\Thesis\"
python scripts/import_results.py "C:\All my stuff\Books\Thesis\p1_jetson-session_<run_id>.zip"
```
Then the Jetson profile is added to `configs/p3b_routers.yaml` as a further cost model (`profiles.Jetson`), with
operating points chosen on val as for the others (pre-registration, change 2), and P3b reports S1–S3 under it too.
Results only count from a clean commit on the Jetson, as on Colab and the laptop.
