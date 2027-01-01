#!/usr/bin/env bash
# SIV-Bench-Hard (official 200 Q) Base vs SFT with one identical config. NOT started yet.
# Usage: bash launch_sivhard.sh <tag> <model_path>     e.g. qwen3omni_base /store/.../Qwen3-Omni-30B-A3B-Instruct
set -euo pipefail
BASE=/store/gaoshuxuan/sivbench_hard_eval
REPO=$BASE/official/sivbench-hard            # official repo @97d2a4fc
VIDEOS=$REPO/videos                          # extracted Release videos.zip, verified
PY=/store/gaoshuxuan/qwen3_omni/venv/bin/python
TAG=${1:?tag}; MODEL=${2:?model path}; CONFIG=omni_av_fps2
OUT=$BASE/results
[[ -e "$OUT/$TAG/raw_predictions.jsonl" ]] && echo "resume: $OUT/$TAG exists, continuing same tag"
"$PY" "$BASE/tools/verify_sivhard_videos.py" --repo "$REPO" --videos "$VIDEOS" >/dev/null \
  || { echo "video verification failed"; exit 1; }
mkdir -p "$BASE/logs"
nohup "$PY" -u "$BASE/tools/run_sivhard_qwen3omni.py" --repo "$REPO" --videos "$VIDEOS" \
  --model "$MODEL" --tag "$TAG" --config "$CONFIG" --out-dir "$OUT" \
  > "$BASE/logs/${TAG}_$(date +%m%d_%H%M).log" 2>&1 < /dev/null &
echo "started $TAG pid=$!"
