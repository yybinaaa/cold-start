#!/usr/bin/env bash
# Usage: bash experiments/run_iter42.sh [worker-count]
set -euo pipefail
trap 'status=$?; printf "[FAIL] 需要 Claude 复核（退出码 %s）：%s\n" "$status" "$BASH_COMMAND" >&2; exit "$status"' ERR
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8

if ! python3 -c 'from importlib.util import find_spec; raise SystemExit(find_spec("xgboost") is None)'; then
    python3 -m pip install xgboost==2.1.4
fi
python3 experiments/audit_iter42.py --self-test
python3 experiments/run_iter42.py first --jobs "${1:-2}"
python3 experiments/audit_iter42.py --phase first
python3 experiments/run_iter42.py second --jobs "${1:-2}"
python3 experiments/audit_iter42.py --phase all
python3 experiments/summarize.py --ref ITER42_ref --glob 'ITER42_*' \
    --metrics ndcg_strat,ndcg_cold,dec_sub_warm,dec_sub_cold
