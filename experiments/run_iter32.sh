#!/usr/bin/env bash
# ITER-32：老店决策模型只在"测试批 − 训练集最晚批次 ≥ 2"时启用（warm_decision_min_gap=2）。
#   ITER-31：老店模型的收益全部来自隔两批的 hidden 场景（换了放行的商品，5/5），隔一批的 public 场景同样是换人但 5/5 变差。
#   验证里这个开关等价于"public 场景沿用 ITER30_ref、hidden 场景沿用 ITER30_wd_all3_notext_b3（当前默认）"，
#   按 ITER-30 结果事先算出的期望：相对当前默认 +0.001131 ± 0.000570（5/5）。这里实跑一遍，核对实现与期望逐值一致后再判定。
#   只试 2：终评隐藏集 B07 与训练集隔两批、公开集 B06 隔一批，取值由赛制决定，不是在验证批上扫出来的。
# 用法：bash experiments/run_iter32.sh（单进程，约 25–30 分钟；可与 selfcheck / time_config 并行）
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -u -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm \
  --set warm_decision_min_gap=2 --tag ITER32_gated
python3 experiments/audit_iter32.py
