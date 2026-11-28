#!/usr/bin/env bash
# ITER-38：类目需求 / 供给比（答疑纪要：supply_count 只做同批同组的相对比较；数据字典：建议 log1p）。
# 两个新的可选特征组（默认不变），在当前默认（ITER-36 / v1.2）上加入，官方五种子配对判定。
#   ct_ratio      cr_dem_per_sup = log1p(demand_index) − log1p(supply_count)，都取当期（batch = Bk）行，B01 缺失保留
#   ct_ratio_rel  cr_dps_pct     = 该比值在本批全部类目里的分位
#                 cr_dps_pct_smc = 同批、同 shop_main_cate（评测分组）商品之间的分位
# 扫描（只算相关，不训练）：评测组内秩相关 B04 +0.118 / B05 +0.071，扣掉已有 log 供给后 +0.068 / +0.040。
# "_main" 只加进主模型 / LambdaRank / XGBoost；"_both" 同时加进老店决策模型（隐藏场景才启用）。
# --warm-decision-set 会整体替换覆盖项，所以四个键都要写全（与默认 warm_decision_overrides 相同，只多了新组）。
# 用法：J=<CPU核数> bash experiments/run_iter38.sh
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}

# xgboost 是官方环境的一部分（2.1.4）；没装就自动装同一版本，版本不对就停下（只在实验脚本里安装）
if ! python3 -c "import xgboost" 2>/dev/null; then
  echo "未安装 xgboost，自动安装 xgboost==2.1.4"
  python3 -m pip install "xgboost==2.1.4"
fi
python3 -c "import sys, xgboost; v = xgboost.__version__; print('xgboost', v); sys.exit(0 if v == '2.1.4' else 1)" \
  || { echo "[FAIL] xgboost 不是官方环境的 2.1.4，停止" >&2; exit 1; }

V="python3 -u -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm"
W="--warm-decision-set"
ALL3=price_fill_cols=price_pct_cate,log_price_rel_cate,price_pct_group
NOTEXT=item,price,shop_snapshot,shop_hist,category_trend,batch_context,target_enc
wd() { echo "$W $ALL3 $W price_fill_method=shop_mean $W n_bags=3 $W feature_groups=$NOTEXT,$1"; }
CMDS=$(mktemp)
trap 'rm -f "$CMDS"' EXIT
{
  echo "$V --tag ITER38_ref"
  echo "$V --tag ITER38_raw_main --add-groups ct_ratio"
  echo "$V --tag ITER38_raw_both --add-groups ct_ratio $(wd ct_ratio)"
  echo "$V --tag ITER38_all_main --add-groups ct_ratio,ct_ratio_rel"
  echo "$V --tag ITER38_all_both --add-groups ct_ratio,ct_ratio_rel $(wd ct_ratio,ct_ratio_rel)"
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个配置（每个 5 种子 × 2 折 × 2 场景），并行 $J"
FAILED=0
xargs -P "$J" -I{} sh -c '{} || { echo "[FAIL] {}" >&2; exit 1; }' < "$CMDS" || FAILED=1

python3 experiments/audit_iter38.py | tee /tmp/iter38_tables.md
if [ "$FAILED" -ne 0 ]; then
  echo "[FAIL] 有配置运行出错（见上方 [FAIL] 行），需要 Claude 复核" >&2
  exit 1
fi
