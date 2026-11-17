#!/usr/bin/env bash
# ITER-09：在当前默认（ITER-05：n_bags=5 + 50% lambdarank 混合 + vector 校准）上逐个去掉特征组，
# 回答赛题的第二个问题——"哪些信号对没有历史的新品真正有效"。
# 与 ITER-01 的消融不同：① 基准是当前默认；② 5 种子配对；③ 用 ITER-08 新增的新店 / 老店分开的决策指标。
# 用法：J=<CPU核数> bash experiments/run_iter09.sh
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}
V="python3 -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm"
CMDS=$(mktemp)

{
  echo "$V --tag ITER09_ref"
  for g in item price attr_text shop_snapshot shop_hist category_trend batch_context target_enc; do
    echo "$V --tag ITER09_no_$g --drop-groups $g"
  done
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个实验（每个 5 种子 × 4 场景折），并行 $J"
xargs -P "$J" -I{} sh -c '{} > /dev/null 2>&1 || echo "[FAIL] {}"' < "$CMDS"
rm -f "$CMDS"

python3 experiments/summarize.py --ref ITER09_ref --glob 'ITER09_*' \
  --metrics ndcg_cold,auc_sa_cold,dec_sub_cold,ndcg_strat,auc_sa_warm,dec_sub_warm
