"""ITER-35 核对与判定：模型侧四个方向（排序专用特征 / 近期加权 / 新店决策模型 / XGBoost 混合）。

1. 核对（不通过即非零退出）：
   - ITER35_ref 与 ITER32_gated 逐值相同（除耗时与 run_info）——默认未变；
   - rank_*：所有决策指标与 ref 逐值相同（只改了 LambdaRank 的输入）；
   - cold_*：排序指标与老店决策与 ref 逐值相同（只改了新店决策）。
2. 判定：按日志 §1.3 对 ITER35_ref 配对五种子（下限 0.001），附四个场景折与四个单项指标的配对差。
3. 耗时：各配置两场景的平均单元秒数。
"""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
SEEDS = (1, 2, 3, 4, 5)
FOLDS = ("B04", "B05")
WEIGHT = {"public": 0.3, "hidden": 0.7}
FLOOR = 0.001
SKIP = {"seconds", "run_info"}
CONFIGS = ("rank_bsp", "rank_twin", "rank_text100", "rank_all", "decay085", "decay07", "decay05",
           "cold_nohist", "cold_warmlike", "xgb3")
DEC_KEYS = ("dec_score", "dec_raw", "dec_sub_warm", "dec_sub_cold", "allow_rate", "avg_loss")
RANK_KEYS = ("ndcg_part", "ndcg_strat", "ndcg_cold")
METRICS = ("ndcg_strat", "ndcg_cold", "dec_sub_warm", "dec_sub_cold")


def cells(tag):
    res = json.loads((RESULTS / (tag + ".json")).read_text(encoding="utf-8"))
    out = {(m["seed"], m["scenario"], m["val_batch"]): m for m in res["results"]}
    want = {(s, sc, f) for s in SEEDS for sc in WEIGHT for f in FOLDS}
    if set(out) != want or res.get("backend") != "lightgbm":
        raise SystemExit("[FAIL] %s：评估单元不是 5 种子 × 2 场景 × 2 折，或 backend 不是 lightgbm" % tag)
    return out


def combined(c, key="total"):
    return np.array([sum(WEIGHT[sc] * np.mean([c[(s, sc, f)][key] for f in FOLDS]) for sc in WEIGHT)
                     for s in SEEDS])


def main():
    ref = cells("ITER35_ref")
    g32 = cells("ITER32_gated")
    missing = [n for n in CONFIGS if not (RESULTS / ("ITER35_%s.json" % n)).exists()]
    for n in missing:
        print("[缺失] ITER35_%s.json 不存在（运行出错？），以下表格不含该配置，需要 Claude 复核" % n)
    C = {name: cells("ITER35_" + name) for name in CONFIGS if name not in missing}

    bad = []
    for k, m in ref.items():
        bad += ["ref vs ITER32_gated %s %s" % (k, x) for x in m if x not in SKIP and m[x] != g32[k][x]]
    for name, c in C.items():
        keys = DEC_KEYS if name.startswith("rank_") else (RANK_KEYS + ("dec_sub_warm",)) if name.startswith("cold_") else ()
        for k in ref:
            bad += ["%s %s %s" % (name, k, x) for x in keys if x in ref[k] and c[k].get(x) != ref[k][x]]
    if bad:
        print("[FAIL] 核对不通过（%d 处），需要 Claude 复核：" % len(bad))
        for b in bad[:30]:
            print("  " + b)
        sys.exit(1)
    print("[OK] ref = ITER32_gated（逐值）；rank_* 的决策指标、cold_* 的排序指标与老店决策都与 ref 逐值相同")

    print("\n| 配置 | 综合分 | 配对 Δ ± σ | 门槛 | 正向种子 | hidden Δ | 判定 |")
    print("|---|---:|---:|---:|---:|---:|---|")
    print("| ref | %.6f | 基准 | | | | |" % combined(ref).mean())
    for name, c in C.items():
        d = combined(c) - combined(ref)
        sd = float(np.std(d, ddof=1))
        thr = max(2 * sd / np.sqrt(len(SEEDS)), FLOOR)
        hid = float(np.mean([c[(s, "hidden", f)]["total"] - ref[(s, "hidden", f)]["total"] for s in SEEDS for f in FOLDS]))
        v = "有效" if d.mean() >= thr and (d > 0).all() and hid >= 0 else \
            ("有害" if d.mean() <= -thr and (d < 0).all() else "持平")
        print("| %s | %.6f | %+.6f ± %.6f | %.6f | %d/5 | %+.6f | %s |" % (
            name, combined(c).mean(), d.mean(), sd, thr, int((d > 0).sum()), hid, v))

    print("\n| 配置 | public·B04 | public·B05 | hidden·B04 | hidden·B05 |\n|---|---:|---:|---:|---:|")
    for name, c in C.items():
        print("| %s | %s |" % (name, " | ".join(
            "%+.6f" % np.mean([c[(s, sc, f)]["total"] - ref[(s, sc, f)]["total"] for s in SEEDS])
            for sc in ("public", "hidden") for f in FOLDS)))

    print("\n单项指标配对差（0.3 / 0.7 加权，括号内为正向种子数）\n")
    print("| 配置 | " + " | ".join(METRICS) + " |\n|---|" + "---:|" * len(METRICS))
    for name, c in C.items():
        row = []
        for key in METRICS:
            d = combined(c, key) - combined(ref, key)
            row.append("%+.6f（%d/5）" % (d.mean(), int((d > 0).sum())))
        print("| %s | %s |" % (name, " | ".join(row)))

    print("\n| 平均单元秒数 | public | hidden |\n|---|---:|---:|")
    for name, c in (("ref", ref),) + tuple(C.items()):
        print("| %s | %.1f | %.1f |" % (name, *[np.mean([c[(s, sc, f)]["seconds"] for s in SEEDS for f in FOLDS])
                                              for sc in ("public", "hidden")]))


if __name__ == "__main__":
    main()
