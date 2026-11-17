#!/usr/bin/env bash
# ITER-03 实验矩阵：评估 ITER-02 新增的开关（多种子平均 / 嵌套校准 / 嵌套阈值 / OOF 分组 / 文本折平均）。
# 每个实验都在 seeds=1,2,3 上跑（配对多种子对比，日志 §1.3），lightgbm 后端，验证协议不变。
# 用法：J=<CPU核数> bash experiments/run_iter03.sh
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}
V="python3 -W ignore experiments/validate.py --seeds 1,2,3 --set backend=lightgbm"
CMDS=$(mktemp)

{
  # 基准（默认配置）
  echo "$V --tag ITER03_ref"
  # A. 多种子平均
  echo "$V --tag ITER03_bag3 --set n_bags=3"
  echo "$V --tag ITER03_bag5 --set n_bags=5"
  # B. 决策校准与阈值（都只用训练集内部的嵌套时间预测拟合）
  echo "$V --tag ITER03_bias --set calibration=bias"
  echo "$V --tag ITER03_vector --set calibration=vector"
  echo "$V --tag ITER03_nested_margin --set margin_mode=nested"
  echo "$V --tag ITER03_bias_nested --set calibration=bias --set margin_mode=nested"
  echo "$V --tag ITER03_vector_nested --set calibration=vector --set margin_mode=nested"
  echo "$V --tag ITER03_vector_nested_min2 --set calibration=vector --set margin_mode=nested --set calib.min_train_batches=2"
  echo "$V --tag ITER03_vector_nested_gap1 --set calibration=vector --set margin_mode=nested --set calib.gap=1"
  echo "$V --tag ITER03_vector_nested_score --set calibration=vector --set margin_mode=nested --set calib.apply_to_score=true"
  # C. OOF 切分与文本测试集预测方式
  echo "$V --tag ITER03_oof_gsb --set oof_scheme=group_shop_batch"
  echo "$V --tag ITER03_text_foldavg --set text_test=fold_avg"
  echo "$V --tag ITER03_oof_gsb_foldavg --set oof_scheme=group_shop_batch --set text_test=fold_avg"
  # D. 组合
  echo "$V --tag ITER03_combo_nobag --set calibration=vector --set margin_mode=nested --set oof_scheme=group_shop_batch --set text_test=fold_avg"
  echo "$V --tag ITER03_combo_bag5 --set n_bags=5 --set calibration=vector --set margin_mode=nested --set oof_scheme=group_shop_batch --set text_test=fold_avg"
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个实验（每个 3 种子 × 4 场景折），并行 $J"
xargs -P "$J" -I{} sh -c '{} > /dev/null 2>&1 || echo "[FAIL] {}"' < "$CMDS"
rm -f "$CMDS"

python3 experiments/summarize.py --ref ITER03_ref --glob 'ITER03_*'
