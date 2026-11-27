#!/usr/bin/env bash
# Record one 8 s play clip of the model-zoo G1 student on every AME-2 training
# terrain, so they can be stitched into one long multi-terrain video.
#
#   GPU=cuda:1 ./record_terrains.sh
#
# Outputs:
#   outputs/videos/clips/<terrain>.mp4      (1280x720, 50 fps, ~8 s)
#   outputs/videos/clips/status.tsv         (terrain, difficulty, exit, result)
#   outputs/videos/clips/logs/<terrain>.log
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AME2="$ROOT/ame2"
CHECKPOINT="$ROOT/modelzoo/g1_gaze_student_16000env_1000it/model_999.pt"
WORK="$AME2/logs/rsl_rl/ame2_gaze_student/video_multiterrain"
CLIPS="${CLIPS_DIR:-$ROOT/outputs/videos/clips}"
case "$CLIPS" in /*) ;; *) CLIPS="$ROOT/$CLIPS" ;; esac
LOGS="$CLIPS/logs"
GPU="${GPU:-cuda:1}"
FIXED="${FIXED_CAM:-0}"
DIFF="${DIFF:-0.6}"
STEPS="${STEPS:-400}"

# Hardest terrains last, so an early abort still leaves useful clips.
TERRAINS=(
    rough boxes obstacles consecutive pallets
    stair_down stair_up stones beam climb_down climb_up gap
)

mkdir -p "$WORK" "$CLIPS" "$LOGS"
[ -f "$WORK/model_999.pt" ] || cp "$CHECKPOINT" "$WORK/model_999.pt"
[ -f "$CLIPS/status.tsv" ] || printf 'terrain\tdifficulty\texit\tresult\n' > "$CLIPS/status.tsv"

cd "$AME2"
for t in "${TERRAINS[@]}"; do
    if [ -s "$CLIPS/$t.mp4" ]; then
        echo "[record] skip $t (already recorded)"
        continue
    fi
    echo "[record] $t @ difficulty $DIFF on $GPU"
    rm -f "$WORK"/videos/play/*.mp4 2>/dev/null
    timeout 900 env ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
        ../.venv/bin/python scripts/rsl_rl/play.py \
        --task Ame2-G1-Gaze-Student-Play \
        --checkpoint "$WORK/model_999.pt" \
        --num_envs 1 --headless --device "$GPU" \
        --video --video_length "$STEPS" --no_markers \
        $( [ "$FIXED" = "1" ] && echo --fixed_cam ) \
        --terrain "$t" --difficulty "$DIFF" > "$LOGS/$t.log" 2>&1
    code=$?
    res=$(grep -o '\[PLAY_RESULT\].*' "$LOGS/$t.log" | tail -1 || true)
    if [ -f "$WORK/videos/play/rl-video-step-0.mp4" ]; then
        cp "$WORK/videos/play/rl-video-step-0.mp4" "$CLIPS/$t.mp4"
    fi
    printf '%s\t%s\t%s\t%s\n' "$t" "$DIFF" "$code" "${res:-no_result}" >> "$CLIPS/status.tsv"
    echo "[record] $t exit=$code ${res:-no_result}"
done

echo "[record] done"
cat "$CLIPS/status.tsv"
