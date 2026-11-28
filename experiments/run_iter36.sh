#!/usr/bin/env bash
# ITER-36：XGBoost 只进排序分（xgb_bags=3, xgb_score_only=true），决策链路只用 LightGBM。
#   ITER-35 xgb3：排序 +0.0036（5/5）但老店决策 −0.0199（0/5）。排序分不用校准后的概率（calib.apply_to_score=false），
#   所以这一配置的排序指标应与 ITER35_xgb3 逐值相同、决策指标应与 ITER35_ref 逐值相同；
#   按 ITER-35 结果事先算出的期望：相对当前默认 +0.002089 ± 0.000836（5/5），hidden +0.001600。这里实跑核对实现，再判定。
# 用法：J=<CPU核数> bash experiments/run_iter36.sh（按折 × 场景拆成 4 个进程）
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}

# xgboost 是官方环境的一部分（2.1.4）；没装就自动装同一版本，版本不对就停下（只在实验脚本里安装）
if ! python3 -c "import xgboost" 2>/dev/null; then
  echo "未安装 xgboost，自动安装 xgboost==2.1.4"
  python3 -m pip install "xgboost==2.1.4"
fi
python3 -c "import sys, xgboost; v = xgboost.__version__; print('xgboost', v); sys.exit(0 if v == '2.1.4' else 1)" \
  || { echo "[FAIL] xgboost 不是官方环境的 2.1.4，停止" >&2; exit 1; }

V="python3 -u -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm --set xgb_bags=3 --set xgb_score_only=true"
CMDS=$(mktemp)
trap 'rm -f "$CMDS"' EXIT
for f in B04 B05; do
  for sc in public hidden; do
    echo "$V --folds $f --scenarios $sc --tag ITER36_xgbscore_${f}_${sc}"
  done
done > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个进程，并行 $J"
xargs -P "$J" -I{} sh -c '{} || { echo "[FAIL] {}" >&2; exit 1; }' < "$CMDS"

python3 experiments/audit_iter36.py | tee /tmp/iter36_tables.md
