#!/usr/bin/env bash
# ITER-27：新店商品单独的放行阈值（ITER-25 开关 cold_decision_margin）。基准 = 当前默认（ITER-26 若改了默认，以新默认为准）。
#   放行条件：E[驳回代价] − E[放行代价] ≥ 阈值；正值更严格（少放），负值更宽松（多放）。
#   只改新店决策，排序分与老店决策不变。nested = 在训练集嵌套时间预测的新店行上自动选阈值。
# 用法：J=<CPU核数> bash experiments/run_iter27.sh
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}
V="python3 -u -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm --set cold_decision_margin=null --save-pred"
CMDS=$(mktemp)
trap 'rm -f "$CMDS"' EXIT

{
  echo "$V --tag ITER27_ref"
  echo "$V --tag ITER27_mcold_m10 --set cold_decision_margin=-1.0"
  echo "$V --tag ITER27_mcold_m05 --set cold_decision_margin=-0.5"
  echo "$V --tag ITER27_mcold_p05 --set cold_decision_margin=0.5"
  echo "$V --tag ITER27_mcold_p10 --set cold_decision_margin=1.0"
  echo "$V --tag ITER27_mcold_nested --set cold_decision_margin=nested"
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个实验（每个 5 种子 × 4 场景折），并行 $J"
xargs -P "$J" -I{} sh -c '{} || { echo "[FAIL] {}" >&2; exit 1; }' < "$CMDS"

python3 experiments/audit_iter27.py --verify-only
python3 experiments/summarize.py --ref ITER27_ref --glob 'ITER27_*' \
  --metrics dec_sub_cold,dec_sub_warm,dec_score,ndcg_part
