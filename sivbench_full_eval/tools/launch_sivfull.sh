#!/usr/bin/env bash
# SIV-Bench Full, official protocol, Qwen2.5-Omni. NOT started by the agent.
# Nothing is inferred from old scripts: env, common module and model paths must be given explicitly
# and are checked against a launch_shard_*.sh of the IntentBench Base/SFT run (REF_LAUNCH).
#
# Required env:
#   SIVFULL_ROOT  deployed sivbench_full_eval dir
#   PY_ENV        Python env dir used by the IntentBench run (has bin/activate)
#   COMMON_DIR    dir containing the qwen25_benchmark_common.py used by the IntentBench run
#   REF_LAUNCH    one launch_shard_*.sh written by the IntentBench run (for the consistency check)
# Optional: GPUS="0 1 2 3", RESUME=1, DATA (default /store/gaoshuxuan/datasets/SIV-Bench)
# Usage: bash launch_sivfull.sh <tag> <model_path> [limit_units]
set -euo pipefail
: "${SIVFULL_ROOT:?}" "${PY_ENV:?}" "${COMMON_DIR:?}" "${REF_LAUNCH:?}"
DATA=${DATA:-/store/gaoshuxuan/datasets/SIV-Bench}
TAG=${1:?tag}; MODEL=${2:?model}; LIMIT=${3:-0}
GPUS=${GPUS:-"0 1 2 3"}; NS=$(wc -w <<<"$GPUS")
MANIFEST=$SIVFULL_ROOT/manifest/sivfull_manifest.json
OUT=$SIVFULL_ROOT/results

# ---- consistency with the IntentBench Base/SFT run -------------------------------------------
[[ -f "$REF_LAUNCH" ]] || { echo "REF_LAUNCH not found: $REF_LAUNCH"; exit 1; }
REF_ENV=$(sed -n 's#^source "\{0,1\}\(.*\)/bin/activate"\{0,1\}$#\1#p' "$REF_LAUNCH" | head -1)
REF_SCRIPT=$(grep -oE 'python[0-9.]* -u "?[^" ]+\.py' "$REF_LAUNCH" | head -1 | sed -E 's/.* "?//')
REF_MODEL=$(grep -oE -- '--model "?[^" ]+' "$REF_LAUNCH" | head -1 | sed -E 's/--model "?//')
REF_COMMON=$(dirname "$REF_SCRIPT")
echo "IntentBench ref: env=$REF_ENV common=$REF_COMMON model=$REF_MODEL"
echo "This run:        env=$PY_ENV common=$COMMON_DIR model=$MODEL"
[[ "$(realpath "$PY_ENV")" == "$(realpath "$REF_ENV")" ]] || { echo "PY_ENV differs from IntentBench run"; exit 1; }
[[ "$(realpath "$COMMON_DIR")" == "$(realpath "$REF_COMMON")" ]] || { echo "COMMON_DIR differs from IntentBench run"; exit 1; }
[[ -f "$COMMON_DIR/qwen25_benchmark_common.py" ]] || { echo "no qwen25_benchmark_common.py in $COMMON_DIR"; exit 1; }
[[ -f "$MODEL/config.json" ]] || { echo "model has no config.json: $MODEL"; exit 1; }
[[ -f "$MANIFEST" ]] || { echo "missing $MANIFEST (run build_manifest.py on the server first)"; exit 1; }
for GPU in $GPUS; do
  FREE=$(nvidia-smi --id="$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  (( FREE >= 50000 )) || { echo "GPU $GPU only has ${FREE} MiB free. Aborting."; exit 1; }
done
if [[ -e "$OUT/$TAG" && "${RESUME:-0}" != 1 ]]; then
  echo "$OUT/$TAG exists. RESUME=1 continues the same tag; never reuse a tag for new settings."; exit 1
fi
mkdir -p "$OUT/$TAG" "$SIVFULL_ROOT/logs"
{ echo "ref_launch=$REF_LAUNCH"; echo "py_env=$(realpath "$PY_ENV")"; echo "common_dir=$(realpath "$COMMON_DIR")";
  echo "common_sha256=$(sha256sum "$COMMON_DIR/qwen25_benchmark_common.py" | cut -d' ' -f1)";
  echo "model=$(realpath "$MODEL")"; echo "ref_model=$REF_MODEL"; } > "$OUT/$TAG/provenance.txt"
K=0
for GPU in $GPUS; do
  JOB="$OUT/$TAG/launch_shard_${K}.sh"
  cat > "$JOB" <<EOF
#!/usr/bin/env bash
source "$PY_ENV/bin/activate"
export CUDA_VISIBLE_DEVICES=$GPU QWEN25_NFRAMES=16 QWEN25_MAX_PIXELS=200704
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export FORCE_QWENVL_VIDEO_READER=decord TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$SIVFULL_ROOT/tools:$COMMON_DIR:\${PYTHONPATH:-}"
python -u "$SIVFULL_ROOT/tools/run_sivfull_qwen25.py" --manifest "$MANIFEST" --video-root "$DATA/origin" \\
  --model "$MODEL" --tag "$TAG" --output-root "$OUT" --shard-id $K --num-shards $NS --limit-units $LIMIT
echo \$? > "$OUT/$TAG/shard_${K}.exitcode"
EOF
  chmod +x "$JOB"
  setsid nohup bash "$JOB" > "$SIVFULL_ROOT/logs/${TAG}_shard${K}_$(date +%m%d_%H%M).log" 2>&1 < /dev/null &
  echo "$!" > "$OUT/$TAG/shard_${K}.pid"; echo "GPU $GPU -> shard $K pid $!"
  K=$((K+1))
done
