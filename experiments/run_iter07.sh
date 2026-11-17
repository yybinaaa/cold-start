#!/usr/bin/env bash
# ITER-07 实验矩阵：以新默认（ITER-05：n_bags=5 + 50% lambdarank 混合 + vector 校准）为基准，评估
#   A. 排序查询范围（ITER-06：rank.query=batch，让分数跨类目可比，对齐跨类目成池的新店 NDCG）
#   B. 排序混合权重（验证批上扫出的参数，按 §1.3 需四个场景×折同向才可进默认）
#   C. 嵌套校准子模型的种子数与最终模型对齐（calib.n_bags）
#   D. 店铺历史动态特征（ITER-06：可选特征组 shop_hist_delta）
#   E. 排序分用校准后概率、排序模型自己的树数
# 每个实验 seeds=1..5（配对多种子，日志 §1.3），lightgbm 后端，验证协议不变。
# 用法：J=<CPU核数> bash experiments/run_iter07.sh
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}
V="python3 -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm"
CMDS=$(mktemp)

{
  echo "$V --tag ITER07_ref"
  # A
  echo "$V --tag ITER07_query_batch --set rank.query=batch"
  echo "$V --tag ITER07_query_batch_w075 --set rank.query=batch --set rank_weight=0.75"
  echo "$V --tag ITER07_query_batch_w1 --set rank.query=batch --set rank_weight=1.0"
  # B
  echo "$V --tag ITER07_w03 --set rank_weight=0.3"
  echo "$V --tag ITER07_w07 --set rank_weight=0.7"
  # C（耗时最高的两项，改默认前必须用 time_config.py 测）
  echo "$V --tag ITER07_calib_bags3 --set calib.n_bags=3"
  echo "$V --tag ITER07_calib_bags5 --set calib.n_bags=5"
  # D
  echo "$V --tag ITER07_hist_delta --add-groups shop_hist_delta"
  # E
  echo "$V --tag ITER07_score_calib --set calib.apply_to_score=true"
  echo "$V --tag ITER07_rank_trees250 --set rank.n_estimators=250"
  echo "$V --tag ITER07_rank_trees600 --set rank.n_estimators=600"
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个实验（每个 5 种子 × 4 场景折），并行 $J"
xargs -P "$J" -I{} sh -c '{} > /dev/null 2>&1 || echo "[FAIL] {}"' < "$CMDS"
rm -f "$CMDS"

python3 experiments/summarize.py --ref ITER07_ref --glob 'ITER07_*'
