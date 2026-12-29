#!/usr/bin/env bash
# SLURM job: own vLLM server on the GPU node + the public goods grid, several games at a time.
# Adjust the #SBATCH lines (partition, account, GPU type, time) to the cluster.
# Guide: docs/README_klaster_qwen27b.md. For cards below 48 GB: scripts/slurm_grid.sh (Ollama).
#
#   PILOT=1 sbatch scripts/slurm_grid_vllm.sh     # two games of 2 months
#   sbatch scripts/slurm_grid_vllm.sh             # whole grid; submit again to continue
#   FULL_HISTORY=1 sbatch scripts/slurm_grid_vllm.sh   # 31 games without talk, farmers see every past month
#   GAMES=29 VARIANTS=talk REPEATS=10 SERIES=v9.0_stability sbatch scripts/slurm_grid_vllm.sh
#                                                    # game 29 ten times, labels qwen27b_r1 ... qwen27b_r10
#
#SBATCH --job-name=pg-qwen
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=72:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=pg-qwen-%j.out

set -uo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO" || exit 1
[ -f scripts/run_grid.py ] || { echo "submit the job from the repository root"; exit 1; }

MODEL="${MODEL:-Qwen/Qwen3.6-27B-FP8}"
LABEL="${LABEL:-qwen27b}"
GAMES="${GAMES:-all}"
# 1: env.full_history=true, a separate result series (v9.0_history), games without talk only
FULL_HISTORY="${FULL_HISTORY:-0}"
case "$FULL_HISTORY" in
  0) VARIANTS="${VARIANTS:-nocom,talk}" ;;
  1) VARIANTS="${VARIANTS:-nocom}"
     [ "$VARIANTS" = nocom ] || { echo "FULL_HISTORY=1 works only without talk: use VARIANTS=nocom, not $VARIANTS"; exit 1; } ;;
  *) echo "FULL_HISTORY must be 0 or 1, not $FULL_HISTORY"; exit 1 ;;
esac
# >1: every game that many times, labels <LABEL>_r1 ... <LABEL>_rN (one server for all of them)
REPEATS="${REPEATS:-1}"
[[ "$REPEATS" =~ ^[1-9][0-9]?$ ]] || { echo "REPEATS must be a whole number from 1 to 99, not $REPEATS"; exit 1; }
# result series publicgoods_<SERIES>; empty: v9.0, or v9.0_history with FULL_HISTORY=1
SERIES="${SERIES:-}"
[[ -z "$SERIES" || "$SERIES" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] \
  || { echo "SERIES may hold only letters, digits, '_', '.' and '-' (e.g. v9.0_stability), not $SERIES"; exit 1; }
[[ "$SERIES" != publicgoods_* ]] || { echo "SERIES without the publicgoods_ prefix: ${SERIES#publicgoods_}"; exit 1; }
CONCURRENT="${CONCURRENT:-10}"
GPUS="${GPUS:-1}"
JOB="${SLURM_JOB_ID:-local}"
export HF_HOME="${HF_HOME:-$REPO/hf_models}" HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

VERSION=v9.0
EXTRA=()
if [ "$FULL_HISTORY" = 1 ]; then
  VERSION=v9.0_history
  EXTRA+=(--extra experiment.env.full_history=true)
fi
[ -n "$SERIES" ] && VERSION="$SERIES"
if [ "${PILOT:-0}" = 1 ]; then
  GAMES=31
  VERSION="${VERSION}_pilot"
  EXTRA+=(--months 2)
fi
# the default series is left to run_grid.py
[ "$VERSION" = v9.0 ] || EXTRA+=(--code-version "$VERSION")
# shows at once if the cluster did not pass FULL_HISTORY to the job
echo "result series: publicgoods_$VERSION, games: $GAMES, variants: $VARIANTS, full history: $FULL_HISTORY, repeats: $REPEATS"
MODELS=()
if [ "$REPEATS" = 1 ]; then
  MODELS=(--model "vllm-$MODEL=$LABEL")
else
  for i in $(seq 1 "$REPEATS"); do MODELS+=(--model "vllm-$MODEL=${LABEL}_r$i"); done
fi

mkdir -p logs/slurm
# a free port, so two jobs on one node do not share a server
PORT=$(.venv/bin/python -c "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")
export VLLM_BASE_URL="http://127.0.0.1:$PORT/v1"
SERVER_LOG="logs/slurm/vllm-$JOB.log"

# No sampling options here or in the games: vLLM then uses the producer's generation_config.json.
PATH="$REPO/.venv-vllm/bin:$PATH" vllm serve "$MODEL" \
  --host 127.0.0.1 --port "$PORT" --tensor-parallel-size "$GPUS" \
  --max-model-len 65536 --gpu-memory-utilization 0.92 \
  --reasoning-parser qwen3 --language-model-only > "$SERVER_LOG" 2>&1 &
SERVER=$!
GRID=""
trap '[ -n "$GRID" ] && kill -TERM "$GRID" 2>/dev/null' TERM INT
trap 'kill "$SERVER" 2>/dev/null' EXIT

echo "waiting for the model server, log: $SERVER_LOG"
for _ in $(seq 1 360); do
  curl -fs "$VLLM_BASE_URL/models" > /dev/null && break
  kill -0 "$SERVER" 2>/dev/null || { echo "THE MODEL SERVER STOPPED:"; tail -30 "$SERVER_LOG"; exit 1; }
  sleep 10
done
curl -fs "$VLLM_BASE_URL/models" > /dev/null || { echo "THE MODEL SERVER DID NOT START WITHIN AN HOUR"; exit 1; }

# -u: progress lines appear in the job output at once
.venv/bin/python -u scripts/run_grid.py \
  "${MODELS[@]}" --games "$GAMES" --variants "$VARIANTS" \
  --concurrent "$CONCURRENT" --offline --log-dir "logs/grid/$JOB" ${EXTRA[@]+"${EXTRA[@]}"} &
GRID=$!
wait "$GRID"; CODE=$?
# a signal ends the first wait early: let the runner stop its games
if kill -0 "$GRID" 2>/dev/null; then wait "$GRID"; CODE=$?; fi
exit "$CODE"
