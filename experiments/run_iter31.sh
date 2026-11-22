#!/usr/bin/env bash
# ITER-31：拆解老店决策模型（ITER-30 默认：同店均值填三列 + 去属性文本，3 个种子）为什么有效、为什么只在 hidden 为正。
#   只跑 B05 的 public / hidden，5 个种子，保存预测（含决策概率与决策间隔），再由 diagnose_iter31.py 逐商品拆解。
#     ref        老店决策不分开（ITER-28 默认，= ITER30_ref）
#     same_b3    老店独立模型，特征不变、3 个种子（只差集成种子的噪声对照）
#     fill_b3    同店均值填三列（= ITER30_wd_all3_b3）
#     notext_b3  去属性文本组（= ITER30_wd_notext_b3）
#     both_b3    两者叠加（= ITER30_wd_all3_notext_b3 = 当前默认）
#   不改默认；排序分和新店决策与 ref 逐位相同。
# 用法：J=<CPU核数> bash experiments/run_iter31.sh
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}
V="python3 -u -W ignore experiments/validate.py --folds B05 --seeds 1,2,3,4,5 --set backend=lightgbm --set warm_decision_overrides={} --save-pred"
W="--warm-decision-set"
ALL3=price_pct_cate,log_price_rel_cate,price_pct_group
NOTEXT=item,price,shop_snapshot,shop_hist,category_trend,batch_context,target_enc
FILL="$W price_fill_cols=$ALL3 $W price_fill_method=shop_mean"
CMDS=$(mktemp)
trap 'rm -f "$CMDS"' EXIT

{
  echo "$V --tag ITER31_ref"
  echo "$V --tag ITER31_same_b3 $W n_bags=3"
  echo "$V --tag ITER31_fill_b3 $FILL $W n_bags=3"
  echo "$V --tag ITER31_notext_b3 $W feature_groups=$NOTEXT $W n_bags=3"
  echo "$V --tag ITER31_both_b3 $FILL $W feature_groups=$NOTEXT $W n_bags=3"
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个配置（每个 5 种子 × B05 × public/hidden），并行 $J"
xargs -P "$J" -I{} sh -c '{} || { echo "[FAIL] {}" >&2; exit 1; }' < "$CMDS"

python3 experiments/diagnose_iter31.py | tee /tmp/iter31_tables.md
