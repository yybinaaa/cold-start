"""ITER-37 核对与判定：排序多样性（xgb5 / xgb8 / xrank3 / xgb5_xrank3）与删特征（drop5 / 10 / 15）。

1. 核对（不通过即非零退出）：
   - ITER37_ref 与 ITER-36 的 4 个结果（= 当前默认）逐值相同（除耗时与 run_info）；
   - 排序多样性的 4 个配置：决策指标与 ref 逐值相同（只改了排序分）。
2. 判定：对 ITER37_ref 按 §1.3 配对五种子（下限 0.001），附四个场景折、四个单项指标与耗时。
缺失的结果文件标为 [缺失]，其余照常输出。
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
RANK_ONLY = ("xgb5", "xgb8", "xrank3", "xgb5_xrank3")
CONFIGS = RANK_ONLY + ("drop5", "drop10", "drop15")
DEC_KEYS = ("dec_score", "dec_raw", "dec_sub_warm", "dec_sub_cold", "allow_rate", "allow_rate_cold",
            "allow_rate_warm", "avg_loss", "avg_loss_cold", "avg_loss_warm", "floor_loss", "best_loss")
METRICS = ("ndcg_strat", "ndcg_cold", "dec_sub_warm", "dec_sub_cold")


def load(tag, need_full=True):
    res = json.loads((RESULTS / (tag + ".json")).read_text(encoding="utf-8"))
    out = {(m["seed"], m["scenario"], m["val_batch"]): m for m in res["results"]}
    want = {(s, sc, f) for s in SEEDS for sc in WEIGHT for f in FOLDS}
    if res.get("backend") != "lightgbm" or (need_full and set(out) != want):
        raise SystemExit("[FAIL] %s：backend 不是 lightgbm，或不是 5 种子 × 2 场景 × 2 折" % tag)
    return out


def combined(c, key="total"):
    return np.array([sum(WEIGHT[sc] * np.mean([c[(s, sc, f)][key] for f in FOLDS]) for sc in WEIGHT)
                     for s in SEEDS])


def main():
    ref = load("ITER37_ref")
    i36 = {}
    for f in FOLDS:
        for sc in WEIGHT:
            i36.update(load("ITER36_xgbscore_%s_%s" % (f, sc), need_full=False))
    missing = [n for n in CONFIGS if not (RESULTS / ("ITER37_%s.json" % n)).exists()]
    for n in missing:
        print("[缺失] ITER37_%s.json 不存在（运行出错？），以下表格不含该配置，需要 Claude 复核" % n)
    C = {n: load("ITER37_" + n) for n in CONFIGS if n not in missing}

    bad = []
    for k, m in ref.items():
        bad += ["ref vs ITER36 %s %s" % (k, x) for x in m if x not in SKIP and m[x] != i36[k].get(x)]
    for n in RANK_ONLY:
        if n in C:
            for k in ref:
                bad += ["%s %s %s" % (n, k, x) for x in DEC_KEYS if C[n][k].get(x) != ref[k].get(x)]
    if bad:
        print("[FAIL] 核对不通过（%d 处），需要 Claude 复核：" % len(bad))
        for b in bad[:30]:
            print("  " + b)
        sys.exit(1)
    print("[OK] ref = ITER-36（逐值）；排序多样性配置的决策指标与 ref 逐值相同")

    print("\n| 配置 | 综合分 | 配对 Δ ± σ | 门槛 | 正向种子 | hidden Δ | 判定 |")
    print("|---|---:|---:|---:|---:|---:|---|")
    print("| ref | %.6f | 基准 | | | | |" % combined(ref).mean())
    for n, c in C.items():
        d = combined(c) - combined(ref)
        sd = float(np.std(d, ddof=1))
        thr = max(2 * sd / np.sqrt(len(SEEDS)), FLOOR)
        hid = float(np.mean([c[(s, "hidden", f)]["total"] - ref[(s, "hidden", f)]["total"] for s in SEEDS for f in FOLDS]))
        v = "有效" if d.mean() >= thr and (d > 0).all() and hid >= 0 else \
            ("有害" if d.mean() <= -thr and (d < 0).all() else "持平")
        print("| %s | %.6f | %+.6f ± %.6f | %.6f | %d/5 | %+.6f | %s |" % (
            n, combined(c).mean(), d.mean(), sd, thr, int((d > 0).sum()), hid, v))

    print("\n| 配置 | public·B04 | public·B05 | hidden·B04 | hidden·B05 |\n|---|---:|---:|---:|---:|")
    for n, c in C.items():
        print("| %s | %s |" % (n, " | ".join(
            "%+.6f" % np.mean([c[(s, sc, f)]["total"] - ref[(s, sc, f)]["total"] for s in SEEDS])
            for sc in ("public", "hidden") for f in FOLDS)))

    print("\n单项指标配对差（0.3 / 0.7 加权，括号内为正向种子数）\n")
    print("| 配置 | " + " | ".join(METRICS) + " |\n|---|" + "---:|" * len(METRICS))
    for n, c in C.items():
        row = []
        for key in METRICS:
            d = combined(c, key) - combined(ref, key)
            row.append("%+.6f（%d/5）" % (d.mean(), int((d > 0).sum())))
        print("| %s | %s |" % (n, " | ".join(row)))

    print("\n| 平均单元秒数 | public | hidden |\n|---|---:|---:|")
    for n, c in (("ref", ref),) + tuple(C.items()):
        print("| %s | %.1f | %.1f |" % (n, *[np.mean([c[(s, sc, f)]["seconds"] for s in SEEDS for f in FOLDS])
                                           for sc in ("public", "hidden")]))


if __name__ == "__main__":
    main()
