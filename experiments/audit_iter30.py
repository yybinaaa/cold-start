#!/usr/bin/env python3
"""核对分流边界，汇总老店决策重试、直接配对及耗时。"""
import argparse
import json
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_iter18 import index_cells
from audit_iter20 import ALL3, compare
from audit_iter22 import UNCHANGED
from summarize import load, metric_by_seed


REF = "ITER30_ref"
PREVIOUS = "ITER22_warmdec_shop_mean_all3"
FILL = {"price_fill_cols": ALL3, "price_fill_method": "shop_mean"}
METRICS = ("total", "dec_score", "dec_sub_warm")
MATCHED = {
    "b3_vs_b5": ("ITER30_wd_all3_b3", PREVIOUS),
    "b1_vs_b3": ("ITER30_wd_all3_b1", "ITER30_wd_all3_b3"),
    "combo_vs_fill": ("ITER30_wd_all3_notext_b3", "ITER30_wd_all3_b3"),
    "combo_vs_notext": ("ITER30_wd_all3_notext_b3", "ITER30_wd_notext_b3"),
}


def trial_overrides(config):
    without_text = [group for group in config["feature_groups"] if group != "attr_text"]
    return {
        "ITER30_wd_all3_b1": dict(FILL, n_bags=1),
        "ITER30_wd_all3_b3": dict(FILL, n_bags=3),
        "ITER30_wd_notext_b3": {"feature_groups": without_text, "n_bags": 3},
        "ITER30_wd_all3_notext_b3": dict(FILL, feature_groups=without_text, n_bags=3),
    }


def verify(ref, old_refs, trials):
    if any(ref["summary"] != old["summary"] or ref["versions"] != old["versions"] for old in old_refs):
        raise ValueError("需要 Claude 复核：ITER30_ref 的 summary 或环境未精确复现历史基准")
    config = ref["config"]
    if config["warm_decision_overrides"] or config["price_fill_cols"] or "attr_text" not in config["feature_groups"]:
        raise ValueError("ITER30_ref 未使用未分流、未填补且含文本的基准")
    expected = trial_overrides(config)
    baseline = index_cells(ref)
    for name, result in trials.items():
        if (result["config"] != dict(config, warm_decision_overrides=expected[name])
                or result["versions"] != ref["versions"] or result["git_commit"] != ref["git_commit"]):
            raise ValueError("%s 的配置、环境或来源与矩阵不一致" % name)
        for cell, row in index_cells(result).items():
            for metric in UNCHANGED:
                if row[metric] != baseline[cell][metric]:
                    raise ValueError("需要 Claude 复核：%s %s 的 %s 与基准不同" % (name, cell, metric))


def elapsed(result):
    return mean(row["seconds"] for row in result["results"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    ref = load(REF)
    old_ref = load("ITER22_ref")
    trials = {name: load(name) for name in trial_overrides(ref["config"])}
    verify(ref, (load("ITER18_ref"), old_ref), trials)
    if args.verify_only:
        print("基准摘要完全复现，80 个候选单元的排序及新店决策指标逐值相同")
        return

    previous = load(PREVIOUS)
    if (previous["versions"] != ref["versions"] or previous["config"]["n_bags"] != 5
            or previous["config"]["warm_decision_overrides"] != FILL):
        raise ValueError("历史五种子对照的填补配置或环境不一致")
    all_trials = {PREVIOUS: previous, **trials}
    comparisons = {
        name: compare(result, old_ref if name == PREVIOUS else ref, METRICS)
        for name, result in all_trials.items()
    }
    order = sorted(trials, key=lambda name: comparisons[name]["total"]["delta"], reverse=True)
    seconds = {name: elapsed(result) for name, result in all_trials.items()}
    seconds[REF], seconds["ITER22_ref"] = elapsed(ref), elapsed(old_ref)
    overhead = {
        name: seconds[name] - seconds["ITER22_ref" if name == PREVIOUS else REF]
        for name in all_trials
    }
    print(json.dumps({
        "source": ref["git_commit"],
        "versions": ref["versions"],
        "summaries": {r["tag"]: r["summary"] for r in (ref, *trials.values())},
        "historical": {PREVIOUS: previous["summary"]},
        "comparisons": comparisons,
        "seconds": seconds,
        "overhead": overhead,
        "efficiency": {name: comparisons[name]["total"]["delta"] / dt if dt > 0 else None
                       for name, dt in overhead.items()},
        "warm_rates": {name: mean(metric_by_seed(r, "dec_sub_warm").values())
                       for name, r in {REF: ref, **all_trials}.items()},
        "order": order,
        "effective": [name for name in order if comparisons[name]["total"]["verdict"] == "effective"],
        "matched": {label: compare(all_trials[higher], all_trials[lower], METRICS)
                    for label, (higher, lower) in MATCHED.items()},
    }, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
