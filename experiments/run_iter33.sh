#!/usr/bin/env bash
# ITER-33：三个新的可选特征组（默认不变），在当前默认（ITER-32）上逐组加入，官方五种子配对判定。
#   shop_past_tiers     本店更早批次训练商品的完整档位分布（sp_*）：历史表只给 S/A 命中率分档，
#                       分不出"过往全 C/D"和"过往有 B"的老店（训练集扫描：当前 S/A 率 5% vs 22%）
#   attr_twin           属性词集合完全相同的更早商品（同款，tw_*）的档位，含"别家店的同款"；本批同款数
#   batch_shop_profile  本店本批上新行为（bsp_*）：类目数、每类目款数、有参照价比例、平均属性种类；无标签
# 老店决策模型（隐藏场景）的特征组在 warm_decision_overrides 里单独列出，"_main" 只加进主模型 / LambdaRank，
# "_both" 同时加进老店决策模型（--warm-decision-set 会整体替换覆盖项，所以四个键都要写全）。
# 用法：J=<CPU核数> bash experiments/run_iter33.sh
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}
V="python3 -u -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm"
W="--warm-decision-set"
ALL3=price_fill_cols=price_pct_cate,log_price_rel_cate,price_pct_group
NOTEXT=item,price,shop_snapshot,shop_hist,category_trend,batch_context,target_enc
wd() { echo "$W $ALL3 $W price_fill_method=shop_mean $W n_bags=3 $W feature_groups=$NOTEXT,$1"; }
CMDS=$(mktemp)
trap 'rm -f "$CMDS"' EXIT

{
  echo "$V --tag ITER33_ref"
  echo "$V --tag ITER33_A_main --add-groups shop_past_tiers"
  echo "$V --tag ITER33_A_both --add-groups shop_past_tiers $(wd shop_past_tiers)"
  echo "$V --tag ITER33_C_main --add-groups attr_twin"
  echo "$V --tag ITER33_C_both --add-groups attr_twin $(wd attr_twin)"
  echo "$V --tag ITER33_B_main --add-groups batch_shop_profile"
  echo "$V --tag ITER33_all_main --add-groups shop_past_tiers,attr_twin,batch_shop_profile"
  echo "$V --tag ITER33_all_both --add-groups shop_past_tiers,attr_twin,batch_shop_profile $(wd shop_past_tiers,attr_twin,batch_shop_profile)"
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个配置（每个 5 种子 × 2 折 × 2 场景），并行 $J"
xargs -P "$J" -I{} sh -c '{} || { echo "[FAIL] {}" >&2; exit 1; }' < "$CMDS"

python3 experiments/summarize.py --ref ITER33_ref --glob 'ITER33_*' \
  --metrics ndcg_strat,ndcg_cold,dec_sub_warm,dec_sub_cold
