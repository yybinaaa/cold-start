#!/usr/bin/env bash
# ITER-20：官方环境复核 ITER-19 的价格相对位置列填补（本地冒烟只看方向，见 ITER-19 条目）。
#   基准 = 当前默认（ITER-17）；只改 price_fill_cols / price_fill_method，不改 scope（ITER-19 里 warm 无收益）。
#   shop_mean_all3 / shop_mean_pct_group / median_rel_cate：本地最好的三个；
#   median_all3：用户最初的方案（三列都用中位数填）；drop_log_price：检验"log_price 不好用"。
# 用法：J=<CPU核数> bash experiments/run_iter20.sh
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}
V="python3 -u -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm"
ALL3=price_pct_cate,log_price_rel_cate,price_pct_group
CMDS=$(mktemp)
trap 'rm -f "$CMDS"' EXIT

{
  echo "$V --tag ITER20_ref"
  echo "$V --tag ITER20_shop_mean_all3 --price-fill-cols $ALL3 --set price_fill_method=shop_mean"
  echo "$V --tag ITER20_shop_mean_pct_group --price-fill-cols price_pct_group --set price_fill_method=shop_mean"
  echo "$V --tag ITER20_median_rel_cate --price-fill-cols log_price_rel_cate --set price_fill_method=median"
  echo "$V --tag ITER20_median_all3 --price-fill-cols $ALL3 --set price_fill_method=median"
  echo "$V --tag ITER20_drop_log_price --drop-features log_price"
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个实验（每个 5 种子 × 4 场景折），并行 $J"
xargs -P "$J" -I{} sh -c '{} || { echo "[FAIL] {}" >&2; exit 1; }' < "$CMDS"

python3 experiments/summarize.py --ref ITER20_ref --glob 'ITER20_*' \
  --metrics ndcg_cold,dec_sub_cold,ndcg_strat,dec_sub_warm,dec_score
