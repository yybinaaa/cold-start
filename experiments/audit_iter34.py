"""ITER-34 核对与汇总：加 B03 时间折后，老店决策模型（ITER-30）与"隔两批才启用"（ITER-32）是否稳定。

三组配置（B04 / B05 复用已有结果，B03 与 public·B02 来自 run_iter34.sh）：
  ref    老店决策不分开          ITER30_ref                + ITER34_ref_B03   + ITER34_ref_B02pub
  warm   老店模型一律启用        ITER30_wd_all3_notext_b3  + ITER34_warm_B03  + ITER34_warm_B02pub
  gated  隔两批才启用（默认）    ITER32_gated              + ITER34_gated_B03
1. 核对：gated 的 B03 单元必须是 public = ref、hidden = warm（逐值，除耗时与 run_info），且老店模型只在 hidden 启用。
2. 表 1：各折 × 场景的 Δ(warm − ref)（综合分与老店决策改善率），逐种子正负。
3. 表 2：同一训练集上"隔一批 vs 隔两批"的自然对照（训练集 {B01} / {B01,B02} / {B01..B03}）。
4. 表 3：两折（B04,B05）与三折（B03,B04,B05）合并后的配对判定（§1.3，下限 0.001）。
结果另存 experiments/results/ITER34_audit.json。
"""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
SEEDS = (1, 2, 3, 4, 5)
WEIGHT = {"public": 0.3, "hidden": 0.7}
FLOOR = 0.001
SKIP = {"seconds", "run_info"}
ARMS = {
    "ref": ("ITER30_ref", "ITER34_ref_B03", "ITER34_ref_B02pub"),
    "warm": ("ITER30_wd_all3_notext_b3", "ITER34_warm_B03", "ITER34_warm_B02pub"),
    "gated": ("ITER32_gated", "ITER34_gated_B03"),
}
CELLS = [("B02", "public"), ("B03", "public"), ("B03", "hidden"), ("B04", "public"), ("B04", "hidden"),
         ("B05", "public"), ("B05", "hidden")]
PAIRS = [("{B01}", ("B02", "public"), ("B03", "hidden")),
         ("{B01,B02}", ("B03", "public"), ("B04", "hidden")),
         ("{B01..B03}", ("B04", "public"), ("B05", "hidden"))]


def load(tag):
    res = json.loads((RESULTS / (tag + ".json")).read_text(encoding="utf-8"))
    if res.get("backend") != "lightgbm":
        raise SystemExit("[FAIL] %s 的 backend 不是 lightgbm" % tag)
    return {(m["seed"], m["scenario"], m["val_batch"]): m for m in res["results"]}


def arm(tags):
    out = {}
    for t in tags:
        for k, m in load(t).items():
            if k in out:
                raise SystemExit("[FAIL] 单元重复：%s（%s）" % (k, t))
            out[k] = m
    return out


def series(c, vb, sc, key="total"):
    return np.array([c[(s, sc, vb)][key] for s in SEEDS])


def verdict(d, hid=None):
    sd = float(np.std(d, ddof=1))
    thr = max(2 * sd / np.sqrt(len(d)), FLOOR)
    if d.mean() >= thr and (d > 0).all() and (hid is None or hid >= 0):
        return "有效"
    if d.mean() <= -thr and (d < 0).all():
        return "有害"
    return "持平"


def combined(c, folds):
    return np.array([sum(WEIGHT[sc] * np.mean([c[(s, sc, f)]["total"] for f in folds]) for sc in WEIGHT)
                     for s in SEEDS])


def main():
    A = {k: arm(v) for k, v in ARMS.items()}
    for name, c in A.items():
        need = {(s, sc, vb) for s in SEEDS for vb, sc in CELLS if not (name == "gated" and vb == "B02")}
        if not need <= set(c):
            raise SystemExit("[FAIL] %s 缺少单元：%s" % (name, sorted(need - set(c))[:5]))

    bad = []
    for s in SEEDS:
        for sc, src in (("public", "ref"), ("hidden", "warm")):
            g, o = A["gated"][(s, sc, "B03")], A[src][(s, sc, "B03")]
            bad += ["B03 %s seed%d %s" % (sc, s, k) for k in g if k not in SKIP and g[k] != o[k]]
            wd = g["run_info"].get("warm_decision") or {}
            if bool(wd.get("applied")) != (sc == "hidden"):
                bad.append("B03 %s seed%d：老店模型 applied=%r" % (sc, s, wd.get("applied")))
        for vb, sc in CELLS:
            wd = A["warm"][(s, sc, vb)]["run_info"].get("warm_decision") or {}
            if vb in ("B02", "B03") and not wd.get("applied"):
                bad.append("warm %s·%s seed%d：老店模型没有启用" % (sc, vb, s))
            if A["ref"][(s, sc, vb)]["run_info"].get("warm_decision"):
                bad.append("ref %s·%s seed%d：不应有老店模型" % (sc, vb, s))
    if bad:
        print("[FAIL] 核对不通过（%d 处），需要 Claude 复核：" % len(bad))
        for b in bad[:30]:
            print("  " + b)
        sys.exit(1)
    print("[OK] gated 的 B03 单元：public = ref、hidden = warm（逐值），老店模型只在 hidden 启用；warm 在 B02/B03 都启用")

    out = {"cells": {}, "pairs": {}, "pooled": {}}
    print("\n### 表 1 · Δ(warm − ref)：老店模型一律启用 vs 不分开\n")
    print("| 折 · 场景 | 训练批 | 批次间隔 | Δ综合 ± σ | 正向种子 | 判定 | Δ老店决策 | 正向种子 |")
    print("|---|---|---:|---:|---:|---|---:|---:|")
    for vb, sc in CELLS:
        v = int(vb[1:])
        last = v - 1 if sc == "public" else v - 2
        d = series(A["warm"], vb, sc) - series(A["ref"], vb, sc)
        dw = series(A["warm"], vb, sc, "dec_sub_warm") - series(A["ref"], vb, sc, "dec_sub_warm")
        out["cells"]["%s·%s" % (sc, vb)] = {"d_total": d.tolist(), "d_dec_sub_warm": dw.tolist(), "verdict": verdict(d)}
        print("| %s·%s | B01–B%02d | %d | %+.6f ± %.6f | %d/5 | %s | %+.6f | %d/5 |" % (
            sc, vb, last, v - last, d.mean(), np.std(d, ddof=1), int((d > 0).sum()), verdict(d),
            dw.mean(), int((dw > 0).sum())))

    print("\n### 表 2 · 同一训练集上的自然对照：隔一批（public） vs 隔两批（hidden），Δ(warm − ref)\n")
    print("| 训练集 | 隔一批 | Δ | 正向 | 隔两批 | Δ | 正向 | 隔两批更好的种子 |")
    print("|---|---|---:|---:|---|---:|---:|---:|")
    for name, (vb1, sc1), (vb2, sc2) in PAIRS:
        d1 = series(A["warm"], vb1, sc1) - series(A["ref"], vb1, sc1)
        d2 = series(A["warm"], vb2, sc2) - series(A["ref"], vb2, sc2)
        out["pairs"][name] = {"gap1": d1.tolist(), "gap2": d2.tolist()}
        print("| %s | %s·%s | %+.6f | %d/5 | %s·%s | %+.6f | %d/5 | %d/5 |" % (
            name, sc1, vb1, d1.mean(), int((d1 > 0).sum()), sc2, vb2, d2.mean(), int((d2 > 0).sum()),
            int((d2 > d1).sum())))

    print("\n### 表 3 · 合并判定（0.3 × public 各折均值 + 0.7 × hidden 各折均值，配对五种子，下限 0.001）\n")
    print("| 对照 | 折 | 配对 Δ ± σ | 正向种子 | hidden Δ | 判定 | 逐种子 Δ |")
    print("|---|---|---:|---:|---:|---|---|")
    for cand, base, label in (("gated", "ref", "隔两批启用 vs 不分开（ITER-32 定版 vs ITER-28）"),
                              ("gated", "warm", "隔两批启用 vs 一律启用（ITER-32 vs ITER-30）"),
                              ("warm", "ref", "一律启用 vs 不分开（ITER-30 vs ITER-28）")):
        for folds in (("B04", "B05"), ("B03", "B04", "B05")):
            d = combined(A[cand], folds) - combined(A[base], folds)
            hid = float(np.mean([series(A[cand], f, "hidden") - series(A[base], f, "hidden") for f in folds]))
            v = verdict(d, hid)
            out["pooled"]["%s_vs_%s/%s" % (cand, base, "+".join(folds))] = {"d": d.tolist(), "hidden": hid, "verdict": v}
            print("| %s | %s | %+.6f ± %.6f | %d/5 | %+.6f | %s | %s |" % (
                label, "+".join(folds), d.mean(), np.std(d, ddof=1), int((d > 0).sum()), hid, v,
                ", ".join("%+.4f" % x for x in d)))

    (RESULTS / "ITER34_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("\n写出 experiments/results/ITER34_audit.json")


if __name__ == "__main__":
    main()
