"""ITER-32 核对与判定：老店决策模型只在隔两批时启用（warm_decision_min_gap=2）。

1. 核对：ITER32_gated 的 public 单元必须与 ITER30_ref 逐值相同、hidden 单元必须与 ITER30_wd_all3_notext_b3
   （当前默认）逐值相同（除耗时与 run_info），且 run_info 里老店模型只在 hidden 单元启用。不满足即非零退出。
2. 判定：按日志 §1.3 的配对五种子规则（下限 0.001），分别对当前默认和 ITER30_ref 给出综合分的配对差。
3. 耗时：三者各场景的平均单元秒数。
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


def cells(tag):
    res = json.loads((RESULTS / (tag + ".json")).read_text(encoding="utf-8"))
    out = {(m["seed"], m["scenario"], m["val_batch"]): m for m in res["results"]}
    want = {(s, sc, f) for s in SEEDS for sc in WEIGHT for f in FOLDS}
    if set(out) != want or len(res["results"]) != len(want):
        raise SystemExit("[FAIL] %s 的评估单元不是 5 种子 × 2 场景 × 2 折" % tag)
    return res, out


def combined(c, key="total"):
    return np.array([sum(WEIGHT[sc] * np.mean([c[(s, sc, f)][key] for f in FOLDS]) for sc in WEIGHT)
                     for s in SEEDS])


def verdict(name, base, cand):
    d = combined(cand) - combined(base)
    sd = float(np.std(d, ddof=1))
    thr = max(2 * sd / np.sqrt(len(SEEDS)), FLOOR)
    hid = float(np.mean([cand[(s, "hidden", f)]["total"] - base[(s, "hidden", f)]["total"]
                         for s in SEEDS for f in FOLDS]))
    same_dir = bool((d > 0).all() or (d < 0).all())
    ok = d.mean() >= thr and (d > 0).all() and hid >= 0
    print("| %s | %.6f | %+.6f ± %.6f | %.6f | %d/5 | %+.6f | %s |" % (
        name, combined(cand).mean(), d.mean(), sd, thr, int((d > 0).sum()), hid,
        "有效" if ok else ("变差" if d.mean() <= -thr and same_dir else "持平")))
    return d


def main():
    _, g = cells("ITER32_gated")
    _, ref = cells("ITER30_ref")
    _, dft = cells("ITER30_wd_all3_notext_b3")

    bad = []
    for k, m in sorted(g.items()):
        src = ref if k[1] == "public" else dft
        for key in m:
            if key not in SKIP and m[key] != src[k][key]:
                bad.append("%s %s：%s = %r，应为 %r" % (k, "ITER30_ref" if k[1] == "public" else "当前默认",
                                                    key, m[key], src[k][key]))
        wd = m["run_info"].get("warm_decision") or {}
        if bool(wd.get("applied")) != (k[1] == "hidden"):
            bad.append("%s：老店模型 applied=%r（应只在 hidden 启用）" % (k, wd.get("applied")))
        if wd.get("max_gap") != (1 if k[1] == "public" else 2):
            bad.append("%s：max_gap=%r" % (k, wd.get("max_gap")))
    if bad:
        print("[FAIL] 与期望不一致（%d 处），需要 Claude 复核：" % len(bad))
        for b in bad[:30]:
            print("  " + b)
        sys.exit(1)
    print("[OK] 20 个单元：public 与 ITER30_ref、hidden 与当前默认逐值相同；老店模型只在 hidden 启用（批次间隔 2）")

    print("\n| 对照 | 综合分 | 配对 Δ ± σ | 门槛 | 正向种子 | hidden Δ | 判定 |")
    print("|---|---:|---:|---:|---:|---:|---|")
    d1 = verdict("隔两批启用 vs 当前默认", dft, g)
    d2 = verdict("隔两批启用 vs ITER30_ref", ref, g)
    print("\n逐种子 Δ（vs 当前默认）：%s" % np.round(d1, 6).tolist())
    print("逐种子 Δ（vs ITER30_ref）：%s" % np.round(d2, 6).tolist())

    print("\n| 平均单元秒数 | public | hidden |\n|---|---:|---:|")
    for name, c in (("ITER30_ref", ref), ("当前默认", dft), ("ITER32_gated", g)):
        print("| %s | %.1f | %.1f |" % (name, *[np.mean([c[(s, sc, f)]["seconds"] for s in SEEDS for f in FOLDS])
                                              for sc in ("public", "hidden")]))


if __name__ == "__main__":
    main()
