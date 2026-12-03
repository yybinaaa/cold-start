#!/usr/bin/env bash
# J=8 bash experiments/run_iter40.sh
set -euo pipefail
cd "$(dirname "$0")/.."
trap 'rc=$?; echo "[FAIL] ITER-40，需 Claude 复核（exit=$rc）" >&2; exit "$rc"' ERR

if ! python3 -c 'import xgboost' 2>/dev/null; then
  python3 -m pip install 'xgboost==2.1.4'
fi
python3 -c 'import xgboost; assert xgboost.__version__ == "2.1.4", xgboost.__version__'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

REPORT_DIR=${REPORT_DIR:-experiments/preds/iter40}
mkdir -p "$REPORT_DIR"
python3 -u -W ignore experiments/run_iter40.py first --jobs "${J:-2}"
python3 experiments/audit_iter40.py --phase first | tee "$REPORT_DIR/first.md"
python3 -u -W ignore experiments/run_iter40.py second --jobs "${J:-2}"
python3 experiments/audit_iter40.py | tee "$REPORT_DIR/all.md"
