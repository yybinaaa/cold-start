#!/usr/bin/env python3
"""复核 ITER-24 的重复实验，汇总单列填补矩阵和匹配对照。"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_iter18 import index_cells
from audit_iter20 import compare
from summarize import load


REF = "ITER24_ref"
COLUMNS = {
    "pct_cate": "price_pct_cate",
    "rel_cate": "log_price_rel_cate",
    "pct_group": "price_pct_group",
}
METHODS = ("p25", "median", "p75", "cate_median", "shop_mean")
REPEATS = {
    REF: "ITER18_ref",
    "ITER24_rel_cate_median": "ITER20_median_rel_cate",
    "ITER24_pct_group_shop_mean": "ITER20_shop_mean_pct_group",
}
METRICS = ("total", "dec_sub_cold", "dec_sub_warm", "ndcg_strat", "ndcg_cold")
ALL_COLUMNS = {"median": "ITER20_median_all3", "shop_mean": "ITER20_shop_mean_all3"}


def tag(column, method):
    return "ITER24_%s_%s" % (column, method)


def check_reproduction():
    failures = []
    for current_tag, historical_tag in REPEATS.items():
        current, historical = load(current_tag), load(historical_tag)
        index_cells(current)
        index_cells(historical)
        if current["summary"] != historical["summary"] or current["versions"] != historical["versions"]:
            failures.append("%s vs %s" % (current_tag, historical_tag))
    if failures:
        raise SystemExit("需要 Claude 复核：摘要或官方环境未复现（%s）" % "；".join(failures))


def verify(ref, trials):
    index_cells(ref)
    config = ref["config"]
    if (config["price_fill_cols"] or config["drop_features"] or config["price_fill_scope"] != "all"
            or config["warm_decision_overrides"]):
        raise ValueError("ITER24_ref 未按未填补的基准运行")
    for short, column in COLUMNS.items():
        for method in METHODS:
            name = tag(short, method)
            result = trials[name]
            index_cells(result)
            expected = dict(config, price_fill_cols=[column], price_fill_method=method)
            if (result["git_commit"] != ref["git_commit"] or result["versions"] != ref["versions"]
                    or result["config"] != expected):
                raise ValueError("%s 的配置、环境或来源与矩阵不一致" % name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduction-only", action="store_true")
    args = parser.parse_args()
    check_reproduction()
    if args.reproduction_only:
        print("基准和两个重复格的 summary 完全复现")
        return

    ref = load(REF)
    trials = {tag(c, m): load(tag(c, m)) for c in COLUMNS for m in METHODS}
    verify(ref, trials)
    comparisons = {name: compare(result, ref, METRICS) for name, result in trials.items()}
    three = {method: load(name) for method, name in ALL_COLUMNS.items()}
    for method, result in three.items():
        expected = dict(ref["config"], price_fill_cols=list(COLUMNS.values()), price_fill_method=method)
        if result["config"] != expected or result["versions"] != ref["versions"]:
            raise ValueError("%s 的三列填补配置或环境与单列矩阵不匹配" % result["tag"])

    order = sorted(trials, key=lambda name: comparisons[name]["total"]["delta"], reverse=True)
    print(json.dumps({
        "source": ref["git_commit"],
        "versions": ref["versions"],
        "columns": COLUMNS,
        "methods": METHODS,
        "summaries": {r["tag"]: r["summary"] for r in (ref, *trials.values())},
        "comparisons": comparisons,
        "order": order,
        "effective": [name for name in order if comparisons[name]["total"]["verdict"] == "effective"],
        "quantiles": {
            c: compare(trials[tag(c, "p75")], trials[tag(c, "p25")], ("total",))["total"]
            for c in COLUMNS
        },
        "category_median": {
            c: {
                m: compare(trials[tag(c, "cate_median")], trials[tag(c, m)], ("total",))["total"]
                for m in ("median", "shop_mean")
            }
            for c in COLUMNS
        },
        "single_vs_three": {
            c: {m: compare(trials[tag(c, m)], r, ("total",))["total"] for m, r in three.items()}
            for c in COLUMNS
        },
    }, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
