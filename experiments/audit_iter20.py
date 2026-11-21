#!/usr/bin/env python3
"""核对 ITER-20 基准和单因素配置，输出五种子配对结果。"""
import json
import sys
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_iter18 import FOLDS, FLOOR, SCENARIO_WEIGHT, SEEDS, index_cells, verdict
from summarize import load, metric_by_seed


REF = "ITER20_ref"
ALL3 = ["price_pct_cate", "log_price_rel_cate", "price_pct_group"]
TRIALS = {
    "ITER20_shop_mean_all3": {"price_fill_cols": ALL3, "price_fill_method": "shop_mean"},
    "ITER20_shop_mean_pct_group": {"price_fill_cols": ["price_pct_group"], "price_fill_method": "shop_mean"},
    "ITER20_median_rel_cate": {"price_fill_cols": ["log_price_rel_cate"], "price_fill_method": "median"},
    "ITER20_median_all3": {"price_fill_cols": ALL3, "price_fill_method": "median"},
    "ITER20_drop_log_price": {"drop_features": ["log_price"]},
}
MATCHED = (
    ("ITER20_shop_mean_all3", "ITER20_median_all3"),
    ("ITER20_shop_mean_all3", "ITER20_shop_mean_pct_group"),
    ("ITER20_median_all3", "ITER20_median_rel_cate"),
)
METRICS = ("total", "ndcg_cold", "dec_sub_cold", "ndcg_strat", "dec_sub_warm", "dec_score")


def verify(ref, trials, historical):
    if ref["summary"] != historical["summary"]:
        raise ValueError("需要 Claude 复核：ITER20_ref 的 summary 未精确复现 ITER18_ref")
    config = ref["config"]
    if (config["price_fill_cols"] or config["drop_features"] or config["price_fill_scope"] != "all"
            or config["warm_decision_overrides"]):
        raise ValueError("ITER20_ref 未按未填补的当前默认运行")
    if ref["versions"] != historical["versions"]:
        raise ValueError("ITER20_ref 未使用历史基准的官方环境")
    index_cells(ref)
    for tag, result in trials.items():
        index_cells(result)
        if (result["git_commit"] != ref["git_commit"] or result["versions"] != ref["versions"]
                or result["config"] != dict(config, **TRIALS[tag])):
            raise ValueError("%s 的配置、环境或来源与矩阵不一致" % tag)


def compare(trial, ref, metrics=METRICS):
    a, b = index_cells(trial), index_cells(ref)
    out = {}
    for metric in metrics:
        ka, kb = metric_by_seed(trial, metric), metric_by_seed(ref, metric)
        values = {str(s): ka[str(s)] - kb[str(s)] for s in SEEDS}
        delta, sd = mean(values.values()), stdev(values.values())
        folds = {
            sc + "_" + batch: mean(a[s, sc, batch][metric] - b[s, sc, batch][metric] for s in SEEDS)
            for sc in SCENARIO_WEIGHT for batch in FOLDS
        }
        hidden = mean(folds["hidden_" + batch] for batch in FOLDS)
        gate = max(2 * sd / sqrt(len(SEEDS)), FLOOR)
        positive = sum(x > 0 for x in values.values())
        out[metric] = {
            "delta": delta, "sd": sd, "gate": gate, "positive": positive,
            "negative": sum(x < 0 for x in values.values()), "hidden": hidden,
            "verdict": verdict(delta, gate, positive, hidden),
            "folds": folds, "by_seed": values,
        }
    return out


def main():
    ref = load(REF)
    trials = {tag: load(tag) for tag in TRIALS}
    verify(ref, trials, load("ITER18_ref"))
    comparisons = {tag: compare(r, ref) for tag, r in trials.items()}
    effective = [tag for tag, row in comparisons.items() if row["total"]["verdict"] == "effective"]
    best = max(effective, key=lambda tag: comparisons[tag]["total"]["delta"]) if effective else None
    result = {
        "source": ref["git_commit"], "versions": ref["versions"],
        "summaries": {r["tag"]: r["summary"] for r in (ref, *trials.values())},
        "comparisons": comparisons,
        "matched": {a + "_vs_" + b: compare(trials[a], trials[b]) for a, b in MATCHED},
        "eligible_default": {"tag": best, "overrides": TRIALS[best]} if best else None,
    }
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
