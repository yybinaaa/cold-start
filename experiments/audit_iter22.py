#!/usr/bin/env python3
"""验收 ITER-22 的基准、分流边界和五种子配对结果。"""
import json
import sys
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_iter18 import SEEDS, index_cells
from audit_iter20 import ALL3, compare
from summarize import load, metric_by_seed


REF = "ITER22_ref"
TRIALS = {
    "ITER22_warmdec_shop_mean_all3": (
        {"price_fill_cols": ALL3, "price_fill_method": "shop_mean"},
        "ITER20_shop_mean_all3",
    ),
    "ITER22_warmdec_shop_mean_pct_group": (
        {"price_fill_cols": ["price_pct_group"], "price_fill_method": "shop_mean"},
        "ITER20_shop_mean_pct_group",
    ),
}
METRICS = ("total", "dec_score", "dec_sub_warm", "dec_sub_cold", "ndcg_part")
WARM_METRICS = ("dec_sub_warm", "avg_loss_warm", "allow_rate_warm")
UNCHANGED = ("ndcg_part", "ndcg_strat", "ndcg_cold", "dec_sub_cold", "avg_loss_cold", "allow_rate_cold")
OTHER_FOLDS = (("public", "B04"), ("public", "B05"), ("hidden", "B05"))


def verify(ref, trials, historical):
    """先核对基准和不应受老店分流影响的指标。"""
    config = ref["config"]
    if any(ref["summary"] != r["summary"] for r in historical):
        raise ValueError("需要 Claude 复核：ITER22_ref 的 summary 未精确复现 ITER18_ref 和 ITER20_ref")
    if (any(ref["versions"] != r["versions"] for r in historical)
            or config["warm_decision_overrides"] or config["price_fill_cols"]):
        raise ValueError("ITER22_ref 未使用相同官方环境和未分流、未填补的基准")
    baseline = index_cells(ref)
    for tag, result in trials.items():
        expected = dict(config, warm_decision_overrides=TRIALS[tag][0])
        if (result["git_commit"] != ref["git_commit"] or result["versions"] != ref["versions"]
                or result["config"] != expected):
            raise ValueError("%s 的配置、环境或来源与矩阵不一致" % tag)
        for cell, row in index_cells(result).items():
            for metric in UNCHANGED:
                if row[metric] != baseline[cell][metric]:
                    raise ValueError("需要 Claude 复核：%s %s 的 %s 与基准不同" % (tag, cell, metric))


def without_early_hidden(trial, ref):
    """三折等权：每个种子先对 public B04/B05 和 hidden B05 的配对差取均值。"""
    a, b = index_cells(trial), index_cells(ref)
    out = {}
    for metric in ("total", "dec_sub_warm"):
        values = [
            mean(a[s, sc, batch][metric] - b[s, sc, batch][metric] for sc, batch in OTHER_FOLDS)
            for s in SEEDS
        ]
        out[metric] = {"delta": mean(values), "sd": stdev(values), "positive": sum(v > 0 for v in values)}
    return out


def main():
    ref = load(REF)
    trials = {tag: load(tag) for tag in TRIALS}
    verify(ref, trials, (load("ITER18_ref"), load("ITER20_ref")))
    comparisons = {tag: compare(r, ref, METRICS) for tag, r in trials.items()}
    matched = {}
    for tag, (overrides, control_tag) in TRIALS.items():
        control = load(control_tag)
        expected = dict(ref["config"], **overrides)
        if control["config"] != expected or control["versions"] != ref["versions"]:
            raise ValueError("%s 与 %s 的填补配置或环境不匹配" % (tag, control_tag))
        split_cells, global_cells = index_cells(trials[tag]), index_cells(control)
        matched[tag] = {
            "global_tag": control_tag,
            "warm_metrics_equal": all(
                all(row[m] == global_cells[cell][m] for m in WARM_METRICS)
                for cell, row in split_cells.items()
            ),
            "global_vs_ref": compare(control, ref, METRICS),
            "split_vs_global": compare(trials[tag], control, METRICS),
        }
    best = max(comparisons, key=lambda tag: comparisons[tag]["total"]["delta"])
    print(json.dumps({
        "source": ref["git_commit"],
        "versions": ref["versions"],
        "summaries": {r["tag"]: r["summary"] for r in (ref, *trials.values())},
        "warm_rates": {
            r["tag"]: mean(metric_by_seed(r, "dec_sub_warm").values()) for r in (ref, *trials.values())
        },
        "comparisons": comparisons,
        "without_hidden_B04": {tag: without_early_hidden(r, ref) for tag, r in trials.items()},
        "matched": matched,
        "best": best,
        "effective": [tag for tag, metrics in comparisons.items() if metrics["total"]["verdict"] == "effective"],
    }, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
