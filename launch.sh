#!/usr/bin/env bash
# Run from a shared training checkout. The offline environment is provided by the caller.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"
OUT="$ROOT/runs/$1"
mkdir -p "$OUT"
export G1_ASSETS="${G1_ASSETS:-$ROOT/../Sisyphus/assets}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$ROOT/env/py311:$PWD:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
PY="${STONE_PYTHON:-$ROOT/../conda_envs/mjlab311/bin/python}"
exec > >(tee -a "$OUT/launch.log") 2>&1
printf 'start %s on %s\n' "$(date -Iseconds)" "$(hostname)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
NG="$("$PY" -c 'import torch; print(torch.cuda.device_count())')"
test "$NG" -gt 0 && test "$NG" -le 8 || exit 1
echo "Visible GPUs: $NG"
run_gpu () {
  local idx=$1
  shift
  local cache="$ROOT/env/cache_$idx"
  mkdir -p "$cache"
  CUDA_VISIBLE_DEVICES=$idx WARP_CACHE_PATH="$cache" "$PY" -u "$@"
}
pids=()
if [[ "$1" == bench* ]]; then
  for ((idx=0;idx<NG;idx++)); do
    run_gpu "$idx" -m stone.bench "$idx" > "$OUT/bench_$idx.log" 2>&1 &
    pids+=($!)
  done
else
  echo "unknown run type"
  exit 2
fi
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
for f in "$OUT"/bench*.log; do tail -8 "$f"; done
echo "end $(date -Iseconds), exit=$rc"
exit "$rc"
