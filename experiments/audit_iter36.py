"""ITER-36 核对与判定：XGBoost 只进排序分（xgb_bags=3, xgb_score_only=true）。

1. 核对（不通过即非零退出）：合并 4 个 ITER36_xgbscore_<折>_<场景>.json 共 20 个单元；每个单元
   - 排序指标（ndcg_part / ndcg_strat / ndcg_cold / per_group / auc_sa*，后者由排序分计算）与 ITER35_xgb3 逐值相同；
   - 决策指标（dec_* / allow_rate* / avg_loss* / floor_loss / best_loss）与 ITER35_ref 逐值相同；
   - total = 0.6 × ndcg_part + 0.4 × dec_score。
2. 判定：对 ITER35_ref（= 当前默认，= ITER32_gated）按 §1.3 配对五种子（下限 0.001）；事先算出的期望 +0.002089（5/5）。
3. 耗时：两场景平均单元秒数，对比 ITER35_ref 与 ITER35_xgb3。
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
RANK_KEYS = ("ndcg_part", "ndcg_strat", "ndcg_cold", "per_group",
             "auc_sa", "auc_sa_cold", "auc_sa_warm")  # auc_sa* 由最终排序分计算（validate.official_metrics）
DEC_KEYS = ("dec_score", "dec_raw", "dec_sub_warm", "dec_sub_cold", "allow_rate", "allow_rate_cold",
            "allow_rate_warm", "avg_loss", "avg_loss_cold", "avg_loss_warm",
            "floor_loss", "best_loss", "n", "n_cold", "n_train")


def load(tag):
    res = json.loads((RESULTS / (tag + ".json")).read_text(encoding="utf-8"))
    if res.get("backend") != "lightgbm":
        raise SystemExit("[FAIL] %s 的 backend 不是 lightgbm" % tag)
    return {(m["seed"], m["scenario"], m["val_batch"]): m for m in res["results"]}


def combined(c, key="total"):
    return np.array([sum(WEIGHT[sc] * np.mean([c[(s, sc, f)][key] for f in FOLDS]) for sc in WEIGHT)
                     for s in SEEDS])


def main():
    ref, xgb = load("ITER35_ref"), load("ITER35_xgb3")
    g = {}
    for f in FOLDS:
        for sc in WEIGHT:
            g.update(load("ITER36_xgbscore_%s_%s" % (f, sc)))
    want = {(s, sc, f) for s in SEEDS for sc in WEIGHT for f in FOLDS}
    if set(g) != want:
        raise SystemExit("[FAIL] ITER36 单元不全：缺 %s" % sorted(want - set(g))[:5])

    bad = []
    for k in sorted(want):
        m = g[k]
        bad += ["%s %s ≠ ITER35_xgb3" % (k, x) for x in RANK_KEYS if m.get(x) != xgb[k].get(x)]
        bad += ["%s %s ≠ ITER35_ref" % (k, x) for x in DEC_KEYS if m.get(x) != ref[k].get(x)]
        if abs(m["total"] - (0.6 * m["ndcg_part"] + 0.4 * m["dec_score"])) > 1e-12:
            bad.append("%s total 不等于 0.6 × ndcg_part + 0.4 × dec_score" % (k,))
    if bad:
        print("[FAIL] 核对不通过（%d 处），需要 Claude 复核：" % len(bad))
        for b in bad[:30]:
            print("  " + b)
        sys.exit(1)
    print("[OK] 20 个单元：排序指标与 ITER35_xgb3 逐值相同，决策指标与 ITER35_ref 逐值相同")

    d = combined(g) - combined(ref)
    sd = float(np.std(d, ddof=1))
    thr = max(2 * sd / np.sqrt(len(SEEDS)), FLOOR)
    hid = float(np.mean([g[(s, "hidden", f)]["total"] - ref[(s, "hidden", f)]["total"] for s in SEEDS for f in FOLDS]))
    v = "有效" if d.mean() >= thr and (d > 0).all() and hid >= 0 else ("有害" if d.mean() <= -thr and (d < 0).all() else "持平")
    print("\n| 对照 | 综合分 | 配对 Δ ± σ | 门槛 | 正向种子 | hidden Δ | 判定 |\n|---|---:|---:|---:|---:|---:|---|")
    print("| XGBoost 只进排序分 vs 当前默认 | %.6f | %+.6f ± %.6f | %.6f | %d/5 | %+.6f | %s |" % (
        combined(g).mean(), d.mean(), sd, thr, int((d > 0).sum()), hid, v))
    print("\n逐种子 Δ：%s（事先算出的期望 +0.002089 ± 0.000836，5/5）" % ", ".join("%+.6f" % x for x in d))

    print("\n| 场景折 | Δ综合 | Δ排序部分 | 正向种子 |\n|---|---:|---:|---:|")
    for sc in WEIGHT:
        for f in FOLDS:
            dt = np.array([g[(s, sc, f)]["total"] - ref[(s, sc, f)]["total"] for s in SEEDS])
            dn = np.mean([g[(s, sc, f)]["ndcg_part"] - ref[(s, sc, f)]["ndcg_part"] for s in SEEDS])
            print("| %s·%s | %+.6f | %+.6f | %d/5 |" % (sc, f, dt.mean(), dn, int((dt > 0).sum())))

    print("\n| 平均单元秒数 | public | hidden |\n|---|---:|---:|")
    for name, c in (("ITER35_ref（当前默认）", ref), ("ITER35_xgb3", xgb), ("ITER36 只进排序分", g)):
        print("| %s | %.1f | %.1f |" % (name, *[np.mean([c[(s, sc, f)]["seconds"] for s in SEEDS for f in FOLDS])
                                              for sc in ("public", "hidden")]))


if __name__ == "__main__":
    main()
