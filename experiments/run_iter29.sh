#!/usr/bin/env bash
# ITER-29：属性文本的更细表示（ITER-28 的开关）。基准 = 当前默认（文本只给 5 个档位概率 + 期望增益）。
#   svd16 / svd32   TF-IDF 降到 16 / 32 维直接作数值特征
#   top50 / top100  最高频的 50 / 100 个属性值各一列 0/1
#   bygroup         按类目组分开训练文本模型（训练文本行 ≥ 600 的组）
#   residual        文本概率减去类目先验（te_cate），只留类目之外的部分
# 用法：J=<CPU核数> bash experiments/run_iter29.sh
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}
V="python3 -u -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm --set text.svd_dims=0 --set text.top_values=0 --set text.by_group=false --set text.residual=false"
CMDS=$(mktemp)
trap 'rm -f "$CMDS"' EXIT

{
  echo "$V --tag ITER29_ref"
  echo "$V --tag ITER29_svd16 --set text.svd_dims=16"
  echo "$V --tag ITER29_svd32 --set text.svd_dims=32"
  echo "$V --tag ITER29_top50 --set text.top_values=50"
  echo "$V --tag ITER29_top100 --set text.top_values=100"
  echo "$V --tag ITER29_bygroup --set text.by_group=true"
  echo "$V --tag ITER29_residual --set text.residual=true"
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个实验（每个 5 种子 × 4 场景折），并行 $J"
xargs -P "$J" -I{} sh -c '{} || { echo "[FAIL] {}" >&2; exit 1; }' < "$CMDS"

python3 experiments/audit_iter29.py --verify-only
python3 experiments/summarize.py --ref ITER29_ref --glob 'ITER29_*' \
  --metrics ndcg_cold,dec_sub_cold,ndcg_strat,dec_sub_warm
