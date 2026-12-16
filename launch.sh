#!/usr/bin/env bash
# One independent full-body PPO experiment for each assigned GPU.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"
TAG="$1"
shift
OUT="$ROOT/runs/$TAG"
mkdir -p "$OUT"
export G1_ASSETS="${G1_ASSETS:-$ROOT/../Sisyphus/assets}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$ROOT/env/py311:$PWD:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
PY="${STONE_PYTHON:-$ROOT/../conda_envs/mjlab311/bin/python}"
exec > >(tee -a "$OUT/launch.log") 2>&1
printf 'start %s on %s\n' "$(date -Iseconds)" "$(hostname)"
git rev-parse --short HEAD 2>/dev/null || true
nvidia-smi --query-gpu=index,name,memory.total --format=csv
NG="$("$PY" -c 'import torch; print(torch.cuda.device_count())')"
test "$NG" -gt 0 && test "$NG" -le 8 || exit 1
echo "Visible GPUs: $NG"
IFS=',' read -ra ids <<< "${CUDA_VISIBLE_DEVICES:-}"
experiment () {
  local k=$1
  shift
  local cfg=()
  case "$k" in
    0) cfg=(--mode hands --seed 13) ;;
    1) cfg=(--mode both --seed 19) ;;
    2) cfg=(--mode chest --slope 14 --mass 40 --speed .21 --moving 0 --seed 27) ;;
    3) cfg=(--mode shoulder --slope 14 --mass 40 --speed .21 --moving 0 --seed 31) ;;
    4) cfg=(--mode hands --style 1.4 --speed .285 --mu .38 --seed 43) ;;
    5) cfg=(--mode back --slope 14 --mass 40 --speed .19 --moving 0 --seed 53) ;;
    6) cfg=(--mode hands --slope 14 --mass 35 --speed .25 --seed 61) ;;
    7) cfg=(--mode free --gait 0 --style 0 --prior 0 --seed 71) ;;
    *) exit 2 ;;
  esac
  if [[ "${COURSE_CHECK:-}" != "" ]]; then
    "$PY" -u -m stone.test_course --name "$COURSE_CHECK" --gpu 64
  fi
  "$PY" -u -m stone.train --resume --out "$OUT/worker_$idx" "${cfg[@]}" "$@"
}
run_gpu () {
  local idx=$1
  shift
  export CUDA_VISIBLE_DEVICES="${ids[$idx]:-$idx}"
  export WARP_CACHE_PATH="$ROOT/env/cache_${TAG}_$idx"
  mkdir -p "$WARP_CACHE_PATH"
  local k=$idx
  case "$TAG" in
    bench*)
      "$PY" -u -m stone.bench "$idx" >> "$OUT/bench_$idx.log" 2>&1
      tail -4 "$OUT/bench_$idx.log"
      if [[ "$TAG" == "bench_h200" ]]; then k=4; fi
      if [[ "$TAG" == "bench_only" ]]; then return; fi ;;
    train*) k=$((idx+$1)); shift ;;
    *) echo "unknown job $TAG"; return 2 ;;
  esac
  experiment "$k" "$@" >> "$OUT/worker_$idx.log" 2>&1
}
pids=()
for ((idx=0;idx<NG;idx++)); do
  run_gpu "$idx" "$@" &
  pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
for f in "$OUT"/*.log; do [[ "$f" == */launch.log ]] || tail -8 "$f"; done
echo "end $(date -Iseconds), exit=$rc"
exit "$rc"
