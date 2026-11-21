#!/usr/bin/env bash
# ITER-18：在新默认（ITER-17：rank_cold_price_mode=mask_new）上
#   ① 复现 ITER16_rank_cold_mask（ITER18_ref 的 summary 必须与它逐位相同）；
#   ② 逐个去掉特征组（同 ITER-09），在合规 asof + 新默认上重测"哪些信号对新店有效"；
#   ③ 价格组拆成"有无参照价"与"价格数值"两半，分别去掉。
# 判定按 §1.3（ITER-17 起下限 0.001）。用法：J=<CPU核数> bash experiments/run_iter18.sh
# SAVE_PRED=1 时额外保留本地预测，供 B05 代价诊断。
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}
V="python3 -u -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm"
if [[ "${SAVE_PRED:-0}" == 1 ]]; then
  V="$V --save-pred"
fi
CMDS=$(mktemp)
trap 'rm -f "$CMDS"' EXIT

{
  echo "$V --tag ITER18_ref"
  for g in item price attr_text shop_snapshot shop_hist category_trend batch_context target_enc; do
    echo "$V --tag ITER18_no_$g --drop-groups $g"
  done
  echo "$V --tag ITER18_no_has_price_ref --drop-features has_price_ref"
  echo "$V --tag ITER18_no_price_numeric --drop-features log_price,price_pct_cate,log_price_rel_cate,price_pct_group"
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个实验（每个 5 种子 × 4 场景折），并行 $J"
xargs -P "$J" -I{} sh -c '{} || { echo "[FAIL] {}" >&2; exit 1; }' < "$CMDS"

python3 experiments/summarize.py --ref ITER18_ref --glob 'ITER18_*' \
  --metrics ndcg_cold,auc_sa_cold,dec_sub_cold,ndcg_strat,auc_sa_warm,dec_sub_warm
