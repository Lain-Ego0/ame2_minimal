#!/bin/bash
# Native (pip-based) launcher for AME-2, for hosts without Docker.
# Uses the Python 3.11 venv at ./.venv (Isaac Sim 5.1.0.0 + Isaac Lab 2.3.2 + this repo's rsl_rl/ame2).
#
#   ./run_native.sh train --task Ame2-G1-Gaze --num_envs 4096 --headless --device cuda:0
#   ./run_native.sh train --task Ame2-G1-Gaze-Student --num_envs 4096 --headless --device cuda:0
#   ./run_native.sh play  --task Ame2-G1-Gaze-Play --checkpoint ../modelzoo/g1_gaze_64000env_10h/model_2400.pt --headless
#   ./run_native.sh list                          # list the registered Ame2 tasks
#
# Everything after the mode is forwarded verbatim to the corresponding script.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$HERE/.venv/bin/python"
[ -x "$PY" ] || { echo "[run_native] missing $PY (create it first, see SETUP_NATIVE.md)" >&2; exit 1; }

MODE=${1:-train}; shift || true

# Isaac Sim / Kit runtime
export ACCEPT_EULA=Y
export OMNI_KIT_ACCEPT_EULA=YES
export PRIVACY_CONSENT=Y
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# Kit exits via _exit(), which drops block-buffered stdout when it is a pipe/file:
# without this, `list` prints nothing and training logs appear in bursts.
export PYTHONUNBUFFERED=${PYTHONUNBUFFERED:-1}

cd "$HERE/ame2"
case "$MODE" in
    train) exec "$PY" scripts/rsl_rl/train.py "$@" ;;
    play)  exec "$PY" scripts/rsl_rl/play.py "$@" ;;
    list)  exec "$PY" scripts/list_envs.py ;;
    *) echo "[run_native] unknown mode '$MODE' (train|play|list)" >&2; exit 1 ;;
esac
