#!/usr/bin/env python3
"""复核新店阈值实验并用本地 B05 预测拆解新店误判代价。"""
import argparse
import json
import sys
from math import isfinite
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_iter18 import (FOLDS, ROOT, SCENARIO_WEIGHT, SEEDS, aggregate_cost, cost_split,
                          index_cells, load_prediction, load_package, make_split)
from audit_iter20 import compare
from summarize import load, metric_by_seed


REF = "ITER27_ref"
NESTED = "ITER27_mcold_nested"
MARGINS = {f"ITER27_mcold_{tag}": margin for tag, margin in (
    ("m10", -1.0), ("m05", -0.5), ("p05", 0.5), ("p10", 1.0), ("nested", "nested"),
)}
METRICS = ("total", "dec_sub_cold", "dec_score")
UNCHANGED = ("ndcg_part", "ndcg_strat", "ndcg_cold", "dec_sub_warm")


def verify(ref, trials, historical):
    if any(ref["summary"] != r["summary"] or ref["versions"] != r["versions"] for r in historical):
        raise ValueError("需要 Claude 复核：基准摘要未精确复现 ITER18_ref 和 ITER26_ref")
    config = ref["config"]
    if config["cold_decision_margin"] is not None or config["rank_weight_cold"] is not None:
        raise ValueError("基准未使用 ITER-26 留下的默认")
    base = index_cells(ref)
    for name, trial in trials.items():
        expected = dict(config, cold_decision_margin=MARGINS[name])
        if (trial["config"] != expected or trial["versions"] != ref["versions"]
                or trial["git_commit"] != ref["git_commit"]):
            raise ValueError("%s 的配置、环境或来源与矩阵不一致" % name)
        for cell, row in index_cells(trial).items():
            for metric in UNCHANGED:
                if row[metric] != base[cell][metric]:
                    raise ValueError("需要 Claude 复核：%s %s 的 %s 改变" % (name, cell, metric))


def nested_margins(result):
    cells = index_cells(result)
    out = {}
    for scenario in SCENARIO_WEIGHT:
        for batch in FOLDS:
            fold = {}
            for seed in SEEDS:
                info = cells[seed, scenario, batch]["run_info"]
                threshold = info.get("cold_margin")
                if threshold is None or not isfinite(threshold):
                    raise ValueError("缺少 %s %s %s 的新店 nested 阈值" % (scenario, batch, seed))
                stats = info.get("cold_margin_stats", {"fallback": "global", "n_nested_cold": 0})
                fold[str(seed)] = {
                    "margin": threshold,
                    "n_nested_cold": stats["n_nested_cold"],
                    "fallback": stats.get("fallback"),
                }
            out[scenario + "_" + batch] = fold
    return out


def b05_costs(results):
    """按评分的新店定义拆解 B05，真值和逐商品预测留在本地。"""
    records = {name: [] for name in results}
    indices = {name: index_cells(result) for name, result in results.items()}
    pkg = load_package(ROOT)
    for scenario in SCENARIO_WEIGHT:
        train, test, truth, _, _ = make_split(pkg, "B05", scenario)
        items = test.set_index("item_id")
        items["tier"] = items.index.map(truth)
        cohort = items[~items["shop_id"].isin(train["shop_id"])]
        for seed in SEEDS:
            for name in results:
                pred = load_prediction(name, seed, scenario, "B05", items)
                row = cost_split(cohort, pred, indices[name][seed, scenario, "B05"], "cold")
                records[name].append(dict(row, age="cold", scenario=scenario, val_batch="B05"))
    return {
        name: {
            **{sc: aggregate_cost(rows, "cold", {sc: 1.0}, ("B05",)) for sc in SCENARIO_WEIGHT},
            "weighted": aggregate_cost(rows, "cold", SCENARIO_WEIGHT, ("B05",)),
        }
        for name, rows in records.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    ref = load(REF)
    trials = {name: load(name) for name in MARGINS}
    verify(ref, trials, (load("ITER18_ref"), load("ITER26_ref")))
    margins = nested_margins(trials[NESTED])
    if args.verify_only:
        print("基准摘要精确复现，100 个候选单元的排序与老店决策指标逐值相同")
        return

    comparisons = {name: compare(trial, ref, METRICS) for name, trial in trials.items()}
    order = sorted(trials, key=lambda name: comparisons[name]["total"]["delta"], reverse=True)
    best_cold = max(trials, key=lambda name: comparisons[name]["dec_sub_cold"]["delta"])
    print(json.dumps({
        "source": ref["git_commit"],
        "versions": ref["versions"],
        "summaries": {r["tag"]: r["summary"] for r in (ref, *trials.values())},
        "cold_rates": {
            name: mean(metric_by_seed(result, "dec_sub_cold").values())
            for name, result in {REF: ref, **trials}.items()
        },
        "comparisons": comparisons,
        "order": order,
        "best_cold": best_cold,
        "effective": [name for name in order if comparisons[name]["total"]["verdict"] == "effective"],
        "nested": margins,
        "b05_costs": b05_costs({REF: ref, order[0]: trials[order[0]], best_cold: trials[best_cold]}),
    }, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
