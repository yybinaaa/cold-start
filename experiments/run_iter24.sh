#!/usr/bin/env bash
# ITER-24：价格相对位置列"只填一列"的官方评估（ITER-23 的开关）。基准 = 当前默认（ITER-17）。
#   列按顺序：price_pct_cate → log_price_rel_cate → price_pct_group；
#   每列 5 种填补：全局 P25 / 全局中位数 / 全局 P75 / 类目中位数（cate_code）/ 同店均值，均按批次截止。
#   共 15 个配置 + 基准。其中两格与 ITER-20 相同，结果必须逐位复现：
#     ITER24_rel_cate_median    == ITER20_median_rel_cate
#     ITER24_pct_group_shop_mean == ITER20_shop_mean_pct_group
# 用法：J=<CPU核数> bash experiments/run_iter24.sh
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}
V="python3 -u -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm"
CMDS=$(mktemp)
trap 'rm -f "$CMDS"' EXIT

{
  echo "$V --tag ITER24_ref"
  for col in price_pct_cate log_price_rel_cate price_pct_group; do
    short=${col#price_}; short=${short#log_price_}
    for m in p25 median p75 cate_median shop_mean; do
      echo "$V --tag ITER24_${short}_${m} --price-fill-cols $col --set price_fill_method=$m"
    done
  done
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个实验（每个 5 种子 × 4 场景折），并行 $J"
xargs -P "$J" -I{} sh -c '{} || { echo "[FAIL] {}" >&2; exit 1; }' < "$CMDS"

python3 experiments/audit_iter24.py --reproduction-only
python3 experiments/summarize.py --ref ITER24_ref --glob 'ITER24_*' \
  --metrics ndcg_strat,ndcg_cold,dec_sub_cold,dec_sub_warm,dec_score
