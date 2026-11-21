#!/usr/bin/env bash
# ITER-16：官方环境评估 ITER-15 的价格缺失开关，以当前默认（ITER-11）为基准，5 种子配对。
#   rank_cold_price_mode=mask_new   只对排序模型（LambdaRank）把新店的 4 个价格数值置空，五分类模型不变（主候选，F64）
#   cold_price_mode=mask_new        对全部模型置空（本地：排序变好、新店决策变差，F63；官方复核机制）
#   te_extra_keys=三键               有无参照价的交叉目标编码（本地持平偏负，F62；官方复核一次）
# 用法：J=<CPU核数> bash experiments/run_iter16.sh
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}
V="python3 -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm"
CMDS=$(mktemp)

{
  echo "$V --tag ITER16_ref"
  echo "$V --tag ITER16_rank_cold_mask --set rank_cold_price_mode=mask_new"
  echo "$V --tag ITER16_cold_mask_new --set cold_price_mode=mask_new"
  echo "$V --tag ITER16_te_hpr3 --te-extra-keys smc_fm_hpr,cg_fm_hpr,cate_hpr"
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个实验（每个 5 种子 × 4 场景折），并行 $J"
xargs -P "$J" -I{} sh -c '{} > /dev/null 2>&1 || echo "[FAIL] {}"' < "$CMDS"
rm -f "$CMDS"

python3 experiments/summarize.py --ref ITER16_ref --glob 'ITER16_*' \
  --metrics ndcg_cold,dec_sub_cold,ndcg_strat,dec_sub_warm,dec_score
