#!/usr/bin/env bash
# ITER-11：缺失值处理（ITER-10 新增的开关），以当前默认（ITER-05）为基准，5 种子配对。
#   price_ref=asof          价格参照按批次截止——合规修复（README §7：无标签特征工程只能取 batch ≤ 当前批次的行）
#   drop is_complete        缺失标记带出的不稳定特征（辛普森悖论 + 批次间翻转，见 F43）
#   +shop_price             用同店有价商品给价格缺失补"店铺价格定位"（本地冒烟有害，官方环境复核一次）
# 用法：J=<CPU核数> bash experiments/run_iter11.sh
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}
V="python3 -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm"
CMDS=$(mktemp)

{
  echo "$V --tag ITER11_ref"
  echo "$V --tag ITER11_asof --set price_ref=asof"
  echo "$V --tag ITER11_no_iscomplete --drop-features is_complete"
  echo "$V --tag ITER11_asof_no_iscomplete --set price_ref=asof --drop-features is_complete"
  echo "$V --tag ITER11_asof_shopprice --set price_ref=asof --add-groups shop_price"
  echo "$V --tag ITER11_asof_noic_shopprice --set price_ref=asof --drop-features is_complete --add-groups shop_price"
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个实验（每个 5 种子 × 4 场景折），并行 $J"
xargs -P "$J" -I{} sh -c '{} > /dev/null 2>&1 || echo "[FAIL] {}"' < "$CMDS"
rm -f "$CMDS"

python3 experiments/summarize.py --ref ITER11_ref --glob 'ITER11_*' \
  --metrics ndcg_cold,dec_sub_cold,ndcg_strat,dec_sub_warm
