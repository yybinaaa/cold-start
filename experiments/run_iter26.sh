#!/usr/bin/env bash
# ITER-26：新店商品单独的 LambdaRank 权重（ITER-25 开关 rank_weight_cold）。基准 = 当前默认（rank_weight=0.5）。
#   只改新店商品的排序分，决策与老店排序分不变。0.3 用来看反方向。
# 用法：J=<CPU核数> bash experiments/run_iter26.sh
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}
V="python3 -u -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm --set rank_weight_cold=null"
CMDS=$(mktemp)
trap 'rm -f "$CMDS"' EXIT

{
  echo "$V --tag ITER26_ref"
  for w in 0.3 0.6 0.7 0.8 1.0; do
    echo "$V --tag ITER26_wcold_${w/./} --set rank_weight_cold=$w"
  done
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个实验（每个 5 种子 × 4 场景折），并行 $J"
xargs -P "$J" -I{} sh -c '{} || { echo "[FAIL] {}" >&2; exit 1; }' < "$CMDS"

python3 experiments/audit_iter26.py --verify-only
python3 experiments/summarize.py --ref ITER26_ref --glob 'ITER26_*' \
  --metrics ndcg_cold,ndcg_strat,ndcg_part,dec_score
