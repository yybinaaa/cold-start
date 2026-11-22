#!/usr/bin/env bash
# ITER-22：官方环境评估 ITER-21 的"新店 / 老店决策分开"：老店商品的放行 / 驳回改用另一套五分类模型
#   （价格相对位置列填补后训练，自带嵌套校准），排序分与新店决策和当前默认逐位相同。
#   ITER-20 官方结果后缩减为两个：同店均值填三列（老店决策 +0.002823，5/5）、同店均值填组内分位（+0.0019，4/5）。
#   去掉 median_rel_cate（官方老店决策 −0.0012）和 shop_mean_rel_group（未经官方验证，本地高估约 4 倍）。
# 用法：J=<CPU核数> bash experiments/run_iter22.sh
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}
V="python3 -u -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm --set warm_decision_overrides={}"
W="--warm-decision-set"
CMDS=$(mktemp)
trap 'rm -f "$CMDS"' EXIT

{
  echo "$V --tag ITER22_ref"
  echo "$V --tag ITER22_warmdec_shop_mean_all3 $W price_fill_cols=price_pct_cate,log_price_rel_cate,price_pct_group $W price_fill_method=shop_mean"
  echo "$V --tag ITER22_warmdec_shop_mean_pct_group $W price_fill_cols=price_pct_group $W price_fill_method=shop_mean"
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个实验（每个 5 种子 × 4 场景折），并行 $J"
xargs -P "$J" -I{} sh -c '{} || { echo "[FAIL] {}" >&2; exit 1; }' < "$CMDS"

python3 experiments/summarize.py --ref ITER22_ref --glob 'ITER22_*' \
  --metrics dec_score,dec_sub_warm,dec_sub_cold,ndcg_part
