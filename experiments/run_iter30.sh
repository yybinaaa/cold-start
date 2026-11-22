#!/usr/bin/env bash
# ITER-30：重试新店 / 老店决策分开（开关 warm_decision_overrides，ITER-21；ITER-22 用 5 个种子 +0.000953、耗时 +69%）。
#   老店决策模型：
#     wd_all3_b1 / b3       同店均值填三列（ITER-20 老店决策增益最大的填补，+0.0028 5/5），种子 1 / 3 个（压耗时）
#     wd_notext_b3          去掉属性文本组（ITER-18：去掉后老店决策 +0.0020），种子 3 个
#     wd_all3_notext_b3     两者叠加，种子 3 个
#   排序分与新店决策与当前默认逐位相同。
# 用法：J=<CPU核数> bash experiments/run_iter30.sh
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}
V="python3 -u -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm --set warm_decision_overrides={}"
W="--warm-decision-set"
ALL3=price_pct_cate,log_price_rel_cate,price_pct_group
NOTEXT=item,price,shop_snapshot,shop_hist,category_trend,batch_context,target_enc
FILL="$W price_fill_cols=$ALL3 $W price_fill_method=shop_mean"
CMDS=$(mktemp)
trap 'rm -f "$CMDS"' EXIT

{
  echo "$V --tag ITER30_ref"
  echo "$V --tag ITER30_wd_all3_b1 $FILL $W n_bags=1"
  echo "$V --tag ITER30_wd_all3_b3 $FILL $W n_bags=3"
  echo "$V --tag ITER30_wd_notext_b3 $W feature_groups=$NOTEXT $W n_bags=3"
  echo "$V --tag ITER30_wd_all3_notext_b3 $FILL $W feature_groups=$NOTEXT $W n_bags=3"
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个实验（每个 5 种子 × 4 场景折），并行 $J"
xargs -P "$J" -I{} sh -c '{} || { echo "[FAIL] {}" >&2; exit 1; }' < "$CMDS"

python3 experiments/audit_iter30.py --verify-only
python3 experiments/summarize.py --ref ITER30_ref --glob 'ITER30_*' \
  --metrics dec_score,dec_sub_warm,dec_sub_cold,ndcg_part
