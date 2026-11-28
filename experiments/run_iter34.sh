#!/usr/bin/env bash
# ITER-34：加 B03 时间折，复核两个风险最大的决定是否稳定（只诊断，不改默认）。
#   ITER-30  老店决策用单独模型（填价格 + 去文本，3 种子）
#   ITER-32  老店决策模型只在隔两批时启用（warm_decision_min_gap=2，当前默认）
#   ref    = 老店决策不分开（warm_decision_overrides={}，ITER-28 行为）
#   warm   = 老店模型一律启用（warm_decision_min_gap=0，ITER-30 行为）
#   gated  = 当前默认
# B03 两个场景都跑；另跑 public·B02（训练集只有 B01），与 hidden·B03 同训练集，组成"隔一批 / 隔两批"的第三组自然对照。
# 注意：hidden·B03 和 public·B02 的训练集只有 B01，店铺历史、类目趋势在训练行全为空，嵌套校准也没有可用批次（退回未校准概率），
#       与终评差别大，只作弱证据。B04 / B05 的结果直接复用 ITER30_ref、ITER30_wd_all3_notext_b3、ITER32_gated。
# 用法：J=<CPU核数> bash experiments/run_iter34.sh
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}
V="python3 -u -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm"
REF="--set warm_decision_overrides={}"
WARM="--set warm_decision_min_gap=0"
CMDS=$(mktemp)
trap 'rm -f "$CMDS"' EXIT

{
  echo "$V --folds B03 --tag ITER34_ref_B03 $REF"
  echo "$V --folds B03 --tag ITER34_warm_B03 $WARM"
  echo "$V --folds B03 --tag ITER34_gated_B03"
  echo "$V --folds B02 --scenarios public --tag ITER34_ref_B02pub $REF"
  echo "$V --folds B02 --scenarios public --tag ITER34_warm_B02pub $WARM"
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个运行，并行 $J"
xargs -P "$J" -I{} sh -c '{} || { echo "[FAIL] {}" >&2; exit 1; }' < "$CMDS"

python3 experiments/audit_iter34.py | tee /tmp/iter34_tables.md
