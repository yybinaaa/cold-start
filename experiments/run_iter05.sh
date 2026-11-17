#!/usr/bin/env bash
# ITER-05 实验矩阵：以新默认（ITER-03：calibration=vector）为基准，评估
#   A. 多种子平均 + 校准的干净组合（ITER-03 没测过）
#   B. 排序专用模型（ITER-04：lambdarank / regression，与期望增益按百分位混合）
#   C. 分组校准、文本表示（ITER-04）
#   D. GBDT 超参（从未调过）
# 每个实验 seeds=1..5（配对多种子，日志 §1.3），lightgbm 后端，验证协议不变。
# 用法：J=<CPU核数> bash experiments/run_iter05.sh
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}
V="python3 -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm"
CMDS=$(mktemp)

{
  echo "$V --tag ITER05_ref"
  # A
  echo "$V --tag ITER05_bag3 --set n_bags=3"
  echo "$V --tag ITER05_bag5 --set n_bags=5"
  echo "$V --tag ITER05_score_calib --set calib.apply_to_score=true"
  # B
  echo "$V --tag ITER05_rank_lambdarank --set rank_model=lambdarank --set rank_weight=1.0"
  echo "$V --tag ITER05_rank_lambdarank_w05 --set rank_model=lambdarank --set rank_weight=0.5"
  echo "$V --tag ITER05_rank_regression_w05 --set rank_model=regression --set rank_weight=0.5"
  # C
  echo "$V --tag ITER05_calib_by_fm --set calib_by=fulfillment"
  echo "$V --tag ITER05_text_char --set text.analyzer=char"
  echo "$V --tag ITER05_text_token_char --set text.analyzer=token_char"
  # D（同时作用于五分类、排序模型和嵌套校准子模型）
  echo "$V --tag ITER05_leaves15 --set gbdt.num_leaves=15"
  echo "$V --tag ITER05_leaves63 --set gbdt.num_leaves=63"
  echo "$V --tag ITER05_mcs20 --set gbdt.min_child_samples=20"
  echo "$V --tag ITER05_mcs80 --set gbdt.min_child_samples=80"
  echo "$V --tag ITER05_trees250 --set gbdt.n_estimators=250"
  echo "$V --tag ITER05_trees600 --set gbdt.n_estimators=600"
  echo "$V --tag ITER05_colsample06 --set gbdt.colsample_bytree=0.6"
  echo "$V --tag ITER05_lambda5 --set gbdt.reg_lambda=5.0"
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个实验（每个 5 种子 × 4 场景折），并行 $J"
xargs -P "$J" -I{} sh -c '{} > /dev/null 2>&1 || echo "[FAIL] {}"' < "$CMDS"
rm -f "$CMDS"

python3 experiments/summarize.py --ref ITER05_ref --glob 'ITER05_*'
