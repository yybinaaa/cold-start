"""ITER-38 核对与判定：类目需求 / 供给比（raw_main / raw_both / all_main / all_both）。

1. 核对（不通过即非零退出）：
   - ITER38_ref 与 ITER37_ref（= 当前默认）逐值相同（除耗时与 run_info）；
   - _both 与同名 _main：public 单元全部指标逐值相同（老店决策模型只在批次间隔 >= 2 时启用）；
     hidden 单元排序类指标（ndcg_* / auc_* / per_group）与主模型校准逐值相同（老店模型只改决策）；
   - _main 的 hidden 单元：老店决策模型的校准、阈值、件数与 ref 逐值相同（覆盖项替换了特征组，新列进不去）；
   - _both 的 hidden 单元：老店决策模型已启用，且老店决策指标与 _main 不同（新列确实进了老店模型）。
     （PR #89 复核修正：原先比较校准参数，hidden·B04 的校准只用全缺新列的 B01 拟合，会误报。）
2. 判定：对 ITER38_ref 按 §1.3 配对五种子（下限 0.001），附四个场景折、四个单项指标与耗时。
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
CONFIGS = ("raw_main", "raw_both", "all_main", "all_both")
SCORE_KEYS = ("ndcg_strat", "ndcg_cold", "ndcg_part", "auc_sa", "auc_sa_cold", "auc_sa_warm", "per_group")
METRICS = ("ndcg_strat", "ndcg_cold", "dec_sub_warm", "dec_sub_cold")
WARM_DEC = ("dec_sub_warm", "allow_rate_warm", "avg_loss_warm")


def load(tag):
    res = json.loads((RESULTS / (tag + ".json")).read_text(encoding="utf-8"))
    out = {(m["seed"], m["scenario"], m["val_batch"]): m for m in res["results"]}
    want = {(s, sc, f) for s in SEEDS for sc in WEIGHT for f in FOLDS}
    if res.get("backend") != "lightgbm" or set(out) != want:
        raise SystemExit("[FAIL] %s：backend 不是 lightgbm，或不是 5 种子 × 2 场景 × 2 折" % tag)
    return out


def combined(c, key="total"):
    return np.array([sum(WEIGHT[sc] * np.mean([c[(s, sc, f)][key] for f in FOLDS]) for sc in WEIGHT)
                     for s in SEEDS])


def main():
    ref = load("ITER38_ref")
    i37 = load("ITER37_ref")
    missing = [n for n in CONFIGS if not (RESULTS / ("ITER38_%s.json" % n)).exists()]
    for n in missing:
        print("[缺失] ITER38_%s.json 不存在（运行出错？），以下表格不含该配置，需要 Claude 复核" % n)
    C = {n: load("ITER38_" + n) for n in CONFIGS if n not in missing}

    bad = []
    for k, m in ref.items():
        bad += ["ref vs ITER37_ref %s %s" % (k, x) for x in m if x not in SKIP and m[x] != i37[k].get(x)]
    for v in ("raw", "all"):
        mn, bt = C.get(v + "_main"), C.get(v + "_both")
        if mn is not None:
            for k in ref:
                if k[1] == "hidden" and mn[k]["run_info"]["warm_decision"] != ref[k]["run_info"]["warm_decision"]:
                    bad.append("%s_main %s 老店决策模型与 ref 不同" % (v, k))
        if mn is None or bt is None:
            continue
        for k in ref:
            keys = [x for x in mn[k] if x not in SKIP] if k[1] == "public" else list(SCORE_KEYS)
            bad += ["%s_both vs %s_main %s %s" % (v, v, k, x) for x in keys if bt[k].get(x) != mn[k].get(x)]
            for x in ("calibration", "margin"):
                if bt[k]["run_info"].get(x) != mn[k]["run_info"].get(x):
                    bad.append("%s_both vs %s_main %s 主模型 %s" % (v, v, k, x))
            if k[1] == "hidden":
                # 修正（PR #89 复核）：原先用"老店校准参数与 ref 不同"判断新列是否进了老店模型。hidden·B04 的
                # 嵌套校准只用 B01 拟合、B02 取校准预测，而 B01 的 demand_index 全缺 → 新列全缺 → 校准模型与 ref
                # 相同，属于误报。改为：主模型与 _main 逐值相同的前提下，老店决策指标与 _main 不同。
                wb = bt[k]["run_info"]["warm_decision"]
                if not wb.get("applied") or all(bt[k][x] == mn[k][x] for x in WARM_DEC):
                    bad.append("%s_both %s 老店决策模型未启用或决策与 _main 相同（新列没进老店模型？）" % (v, k))
    if bad:
        print("[FAIL] 核对不通过（%d 处），需要 Claude 复核：" % len(bad))
        for b in bad[:30]:
            print("  " + b)
        sys.exit(1)
    print("[OK] ref = ITER37_ref（逐值）；_both 与 _main 的 public 单元与排序指标逐值相同；"
          "_main 的老店模型 = ref；_both 的老店决策与 _main 不同（用上了新列）")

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
