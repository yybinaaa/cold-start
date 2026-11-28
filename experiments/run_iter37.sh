#!/usr/bin/env bash
# ITER-37：沿"降方差"方向的两组实验（都在当前默认 ITER-36 上，官方五种子配对）。
#   排序多样性：XGBoost 五分类 3 → 5 / 8 个（只进排序分）；另加 3 个 XGBoost 排序模型（xgb_rank_bags，rank:ndcg）
#               与 5 袋 LambdaRank 一起平均。只改排序分，决策逐值不变（审计核对）。
#   删特征：按 B01–B03 训练商品上的 gain 重要性（不碰验证批标签）删掉最不重要的 5 / 10 / 15 列。
# 用法：J=<CPU核数> bash experiments/run_iter37.sh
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

python3 -u -W ignore experiments/importance_iter37.py
drop() { python3 -c "import json; print(','.join(json.load(open('experiments/results/ITER37_importance.json'))['drop$1']))"; }
D5=$(drop 5); D10=$(drop 10); D15=$(drop 15)

V="python3 -u -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm"
CMDS=$(mktemp)
trap 'rm -f "$CMDS"' EXIT
{
  echo "$V --tag ITER37_ref"
  echo "$V --tag ITER37_xgb5 --set xgb_bags=5"
  echo "$V --tag ITER37_xgb8 --set xgb_bags=8"
  echo "$V --tag ITER37_xrank3 --set xgb_rank_bags=3"
  echo "$V --tag ITER37_xgb5_xrank3 --set xgb_bags=5 --set xgb_rank_bags=3"
  echo "$V --tag ITER37_drop5 --drop-features $D5"
  echo "$V --tag ITER37_drop10 --drop-features $D10"
  echo "$V --tag ITER37_drop15 --drop-features $D15"
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个配置（每个 5 种子 × 2 折 × 2 场景），并行 $J"
FAILED=0
xargs -P "$J" -I{} sh -c '{} || { echo "[FAIL] {}" >&2; exit 1; }' < "$CMDS" || FAILED=1

python3 experiments/audit_iter37.py | tee /tmp/iter37_tables.md
if [ "$FAILED" -ne 0 ]; then
  echo "[FAIL] 有配置运行出错（见上方 [FAIL] 行），需要 Claude 复核" >&2
  exit 1
fi
