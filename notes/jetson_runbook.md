# Jetson Nano 4 GB: runbook

_Written 2026-11-27. Design and the reasons behind it: `notes/jetson_plan.md`. Older setup notes (superseded where they
differ): `notes/jetson_setup.md`._

Three machines take part. Each step says where it runs.

| Where | What runs there |
|---|---|
| **Laptop** (Claude runs these) | nested ladder, GGUF export, numerical checks, query export, Q8_0 outcome run, analysis |
| **Colab** (you) | outcome matrix of the three new (aligned) variants, notebook cell 7e |
| **Jetson Nano** (you, over SSH) | the measurement session: latency, energy, memory, swap cost, live answers |

---

## 0. Before you start (laptop, done by Claude after your go-ahead)
1. Commit the code (clean commit), then:
   - `scripts/p1_nested_ladder.py`: three plan files `flapnest_0.10/0.20/0.35` + `ladder.json` (with SHA-256);
   - `scripts/p4_export_gguf.py`: the model files for the Nano (below);
   - `scripts/p4_verify_gguf.py`: checks that the files compute exactly the pruned models;
   - `scripts/p5_export_queries.py`: the questions for the live check (`nano_live.jsonl`, 10 per task);
   - `scripts/p5_export_router_probe.py`: tokenizer + embedding table for the router-overhead step (`router_probe/`).
2. You get a list of files to copy, and a git bundle of the repo (no GitHub login needed on the Nano).

## 1. Colab (you, ~5 GPU-hours, can run while the Nano is being set up)
1. Upload the three files `results/p1/<run_id>_nested_ladder/plans/flapnest_*.safetensors` from the laptop to
   `MyDrive/qacr/plans/`.
2. Open `notebooks/run_colab.ipynb`, run cells 1–6 as usual (branch name as Claude tells you), then cell **7e**.
   It checks the plan hashes, then runs test and train/val outcomes for the three variants. Re-run the cell after a
   disconnect; finished parts are skipped.
3. When it prints the zip command, run it, download `p5_flapnest_outcomes.zip` and put it in the Thesis folder.

## 2. Jetson Nano: one-time setup (you)
**Hardware.** 5 V 4 A barrel-jack supply with the **J48 jumper** fitted (micro-USB power is not enough), heatsink
fan connected, Ethernet cable. Boot it into Ubuntu and create the user.

**2.1 Identify the board** (the plan works for both the original Nano and an Orin Nano 4 GB, but the power mode
number differs). From the laptop, in the repo folder:
```powershell
scp scripts/jetson_check.sh <user>@<jetson-ip>:~/
ssh <user>@<jetson-ip> "bash ~/jetson_check.sh 2>&1 | tee ~/jetson_check.txt"
scp <user>@<jetson-ip>:~/jetson_check.txt .
```
Paste `jetson_check.txt` to Claude.

**2.2 Packages, Docker, headless mode** (on the Nano, over `ssh <user>@<jetson-ip>`):
```bash
sudo apt update && sudo apt install -y git tmux zip docker.io
sudo usermod -aG docker $USER            # then log out and back in (exit, ssh again)
docker run --rm hello-world               # must print "Hello from Docker!"
sudo systemctl set-default multi-user.target && sudo reboot   # no desktop: frees ~1 GB of the 4 GB
```
(JetPack images usually already have Docker; `apt` then just confirms it. Undo headless mode later with
`sudo systemctl set-default graphical.target && sudo reboot`.)

**2.3 Free space.** `df -h /` must show **at least 15 GB free** (models ≈ 8 GB, container ≈ 1 GB, build ≈ 1 GB).
A 16 GB eMMC module is too small: then put the models on the SD card or a USB SSD and tell Claude the path
(you will pass it as `QACR_MODELS_DIR=/media/<...>/qacr-models` in front of every `bash jetson/run.sh` command).

**2.4 Code** (from the laptop; the bundle keeps the exact commit hashes, so runs stay traceable):
```powershell
git bundle create qacr.bundle HEAD
scp qacr.bundle <user>@<jetson-ip>:~/
```
On the Nano:
```bash
git clone ~/qacr.bundle ~/flap-routing && cd ~/flap-routing && git log -1 --oneline
```
For later code updates: make a new bundle on the laptop, copy it, then on the Nano
`cd ~/flap-routing && git pull ~/qacr.bundle HEAD`.

**2.5 Model files** (from the laptop; about 8 GB, a few minutes over Ethernet):
```powershell
ssh <user>@<jetson-ip> "mkdir -p ~/qacr-models"
scp .deps/models/smollm2-1.7b-nested-q8_0.gguf .deps/models/smollm2-1.7b-perm-q8_0.gguf .deps/models/smollm2-1.7b-flapnest_0.10-q8_0.gguf .deps/models/smollm2-1.7b-flapnest_0.20-q8_0.gguf .deps/models/smollm2-1.7b-flapnest_0.35-q8_0.gguf .deps/models/ladder_table.json .deps/models/verify_sequences.txt .deps/models/verify_reference_q8_0.json .deps/models/nano_live.jsonl <user>@<jetson-ip>:~/qacr-models/
scp -r .deps/models/router_probe <user>@<jetson-ip>:~/qacr-models/
```
Then compare checksums with the `manifest.json` of the export run (Claude gives you the list):
```bash
cd ~/qacr-models && sha256sum *.gguf
```

**2.6 Build** (on the Nano, ~30–60 min; the first run also downloads the Ubuntu 22.04 container image):
```bash
cd ~/flap-routing
tmux new -s qacr            # keeps running if SSH drops; reattach with: tmux attach -t qacr
bash jetson/run.sh build
bash jetson/run.sh test
```
`build` ends by printing the qacr-bench usage line. If the compiler is killed ("out of memory"), run
`JOBS=1 bash jetson/run.sh build`.

## 3. Jetson Nano: measurement session (you)
Every time the board has been rebooted, first:
```bash
cd ~/flap-routing && sudo bash jetson/host_prepare.sh
```
It sets the power mode (default `NVP_MODE=0`, MAXN 10 W on the original Nano), locks the clocks (`jetson_clocks`),
runs the fan at full speed, and writes `jetson/host_state.json`. The session refuses to start without it.
For an Orin Nano, Claude will tell you which `NVP_MODE` to use after the device check.

Then, inside `tmux`, run the steps **one at a time** and paste the last ~20 lines of each to Claude:

| Command | Takes | What it measures |
|---|---|---|
| `bash jetson/run.sh session smoke` | ~5 min | speed of each variant; prints the run id and projected durations |
| `bash jetson/run.sh session verify <run_id>` | ~5 min | nested model = stand-alone pruned files, bit for bit, on the Nano |
| `bash jetson/run.sh session profile <run_id>` | ~60–90 min | the cost model: latency + energy per variant, 3 rounds |
| `bash jetson/run.sh session accept <run_id>` | ~20 min | nested runtime vs stand-alone files (speed within ±5%) |
| `bash jetson/run.sh session swap <run_id>` | ~10 min | cost of swapping variants by reloading files (deployment mode C) |
| `bash jetson/run.sh session live <run_id>` | ~30–60 min | 70 test questions × 4 variants, answered live, variant switched per query |
| `bash jetson/run.sh session router <run_id>` | ~2 min | router overhead per query on the Nano's CPU |

`<run_id>` is printed by the smoke step (e.g. `20261129-101500_nano_session`); passing it adds the next step to the
same session. Rules while a step runs: nothing else on the board, do not unplug Ethernet or power, keep the fan on.
If a step is interrupted, run the same command again: finished measurements are kept.

## 4. Getting the results back (you)
On the Nano:
```bash
cd ~/flap-routing && zip -r ~/p5_nano-session_<run_id>.zip results/p5/<run_id>
```
On the laptop (PowerShell, Thesis folder naming as usual):
```powershell
scp <user>@<jetson-ip>:~/p5_nano-session_<run_id>.zip "C:\All my stuff\Books\Thesis\"
```
Tell Claude; it imports the zip, parses the live answers (`scripts/p5_score_llamacpp.py --live`) and adds the Nano
cost model to P3b.

## What to send Claude, in order
1. `jetson_check.txt` (2.1)
2. output of `bash jetson/run.sh test` (2.6)
3. the last lines of each session step (3)
4. the zip (4) and the Colab zip (1.3)
