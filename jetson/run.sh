#!/usr/bin/env bash
# Start the measurement container with the repo and the models mounted, then run a command in it.
#   bash jetson/run.sh build                        # build llama.cpp + patch (once, ~30-60 min on the Nano)
#   bash jetson/run.sh test                         # unit tests that run on the device
#   bash jetson/run.sh session smoke                # session steps: smoke | verify | profile | accept | swap | live
#   bash jetson/run.sh session profile <run_id>     # add steps to an existing session (resume)
#   bash jetson/run.sh shell                        # interactive shell in the container
# --privileged: lets the driver drop the page cache for cold-load measurements (deployment mode C).
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$(pwd)"
MODELS="${QACR_MODELS_DIR:-$HOME/qacr-models}"
IMG=qacr-nano:1
docker image inspect "$IMG" >/dev/null 2>&1 || docker build -t "$IMG" jetson
cmd="${1:-shell}"; shift || true
case "$cmd" in
  build)   inner="bash jetson/build_llama.sh" ;;
  test)    inner="python3 -m pip install -q --user pytest==8.4.2 >/dev/null 2>&1 || true; PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/test_jetson_power.py tests/test_nano_session.py" ;;
  session) steps="${1:?steps}"; rid="${2:-}"
           inner="python3 scripts/p5_nano_session.py --config configs/p5_nano_session.yaml --steps $steps ${rid:+--run-id $rid}" ;;
  shell)   inner="bash" ;;
  *) echo "unknown command $cmd"; exit 2 ;;
esac
# the container runs as root (page-cache drop); hand the files it writes back to the host user afterwards
own="$(id -u):$(id -g)"
docker run --rm -it --privileged --network host \
  -v "$REPO":/work -v "$MODELS":/models -e QACR_MODELS_DIR=/models -w /work "$IMG" \
  bash -lc "git config --global --add safe.directory /work; $inner; rc=\$?; chown -R $own /work/results /work/.deps-nano /work/jetson 2>/dev/null; exit \$rc"
