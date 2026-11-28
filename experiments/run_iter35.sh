#!/usr/bin/env bash
# ITER-35：模型侧四个方向（全部默认关闭），在当前默认（ITER-32 = 定版 v1.1）上逐个加，官方五种子配对判定。
#   排序专用特征  rank_extra_groups / rank_text_top_values：只进 LambdaRank，五分类与决策逐位不变。
#                 依据：ITER-33 上新行为 / 同款让新店排序 +0.003 / +0.001 但伤了决策；ITER-29 高频属性 100 列新店排序 +0.0075
#   近期加权      sample_weight_decay：训练行权重 = decay^(最晚批次 − 本行批次)。从没试过；B05 老店档位明显好于训练集
#   新店决策模型  cold_decision_overrides：新店商品的决策用另一套五分类（同老店模型的做法），排序与老店决策不变
#   XGBoost 混合  xgb_bags：5 个 LightGBM 之外再平均 3 个 XGBoost 五分类（老店模型 / 新店模型 / 嵌套校准同样混入）
# 用法：J=<CPU核数> bash experiments/run_iter35.sh
set -euo pipefail
cd "$(dirname "$0")/.."
J=${J:-2}

# xgb3 需要 xgboost。它是官方环境的一部分（2.1.4，见 AGENTS.md）；当前环境没装就自动装同一版本，版本不对就停下。
# 只在实验脚本里安装：predict.py / coldstart 在终评时不能联网，靠官方环境预装。
if ! python3 -c "import xgboost" 2>/dev/null; then
  echo "未安装 xgboost，自动安装 xgboost==2.1.4"
  python3 -m pip install "xgboost==2.1.4"
fi
python3 -c "import sys, xgboost; v = xgboost.__version__; print('xgboost', v); sys.exit(0 if v == '2.1.4' else 1)" \
  || { echo "[FAIL] xgboost 不是官方环境的 2.1.4，停止" >&2; exit 1; }
V="python3 -u -W ignore experiments/validate.py --seeds 1,2,3,4,5 --set backend=lightgbm"
C="--cold-decision-set"
NOHIST=item,price,attr_text,shop_snapshot,category_trend,batch_context,target_enc
NOTEXT=item,price,shop_snapshot,shop_hist,category_trend,batch_context,target_enc
CMDS=$(mktemp)
trap 'rm -f "$CMDS"' EXIT

{
  echo "$V --tag ITER35_ref"
  echo "$V --tag ITER35_rank_bsp --set rank_extra_groups=batch_shop_profile"
  echo "$V --tag ITER35_rank_twin --set rank_extra_groups=attr_twin"
  echo "$V --tag ITER35_rank_text100 --set rank_text_top_values=100"
  echo "$V --tag ITER35_rank_all --set rank_extra_groups=batch_shop_profile,attr_twin --set rank_text_top_values=100"
  echo "$V --tag ITER35_decay085 --set sample_weight_decay=0.85"
  echo "$V --tag ITER35_decay07 --set sample_weight_decay=0.7"
  echo "$V --tag ITER35_decay05 --set sample_weight_decay=0.5"
  echo "$V --tag ITER35_cold_nohist $C feature_groups=$NOHIST"
  echo "$V --tag ITER35_cold_warmlike $C price_fill_cols=price_pct_cate,log_price_rel_cate,price_pct_group $C price_fill_method=shop_mean $C feature_groups=$NOTEXT $C n_bags=3"
  echo "$V --tag ITER35_xgb3 --set xgb_bags=3"
} > "$CMDS"

echo "共 $(wc -l < "$CMDS") 个配置（每个 5 种子 × 2 折 × 2 场景），并行 $J"
# 某个配置运行出错时其余照常跑完，审计照常输出（缺失的配置会被标出），最后以非零状态退出
FAILED=0
xargs -P "$J" -I{} sh -c '{} || { echo "[FAIL] {}" >&2; exit 1; }' < "$CMDS" || FAILED=1

python3 experiments/audit_iter35.py | tee /tmp/iter35_tables.md
if [ "$FAILED" -ne 0 ]; then
  echo "[FAIL] 有配置运行出错（见上方 [FAIL] 行），需要 Claude 复核" >&2
  exit 1
fi
