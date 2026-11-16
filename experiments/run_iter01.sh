#!/usr/bin/env bash
# ITER-01 实验矩阵：在官方版本环境（lightgbm 后端）下重建基线、估噪声、做消融与决策诊断。
# 用法：J=2 bash experiments/run_iter01.sh      # J = 并行进程数，不要超过 CPU 核数
# 结果：experiments/results/ITER01_*.json；最后打印相对 ITER01_full_lgbm 的对比表。
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}
V="python3 -W ignore experiments/validate.py"
CMDS=$(mktemp)

{
  # 1) 基线：两个后端
  echo "$V --tag ITER01_full_lgbm --set backend=lightgbm"
  echo "$V --tag ITER01_full_sklearn --set backend=sklearn"
  # 2) 噪声：换随机种子
  for s in 1 2 3; do echo "$V --tag ITER01_seed$s --set backend=lightgbm --set seed=$s"; done
  # 3) 特征组消融（逐个去掉）
  for g in item price attr_text shop_snapshot shop_hist category_trend batch_context target_enc; do
    echo "$V --tag ITER01_abl_no_$g --set backend=lightgbm --drop-groups $g"
  done
  # 4) 店铺历史对齐隐藏榜 / 模拟冷启动
  echo "$V --tag ITER01_train_lag1 --set backend=lightgbm --set train_hist_lag=1"
  echo "$V --tag ITER01_coldmask20 --set backend=lightgbm --set cold_mask_frac=0.2"
  echo "$V --tag ITER01_coldmask40 --set backend=lightgbm --set cold_mask_frac=0.4"
  # 5) 决策阈值诊断（只看曲线形状，不据此直接改默认值，避免对验证批过拟合）
  for m in -0.5 -0.25 0.25 0.5; do
    echo "$V --tag ITER01_margin${m} --set backend=lightgbm --set decision_margin=$m"
  done
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个实验，并行 $J"
xargs -P "$J" -I{} sh -c '{} > /dev/null 2>&1 || echo "[FAIL] {}"' < "$CMDS"
rm -f "$CMDS"

python3 experiments/summarize.py --ref ITER01_full_lgbm --glob 'ITER01_*'
