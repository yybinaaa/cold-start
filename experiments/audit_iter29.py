#!/usr/bin/env python3
"""复核属性文本表示矩阵，汇总五种子配对结果和单次耗时。"""
import argparse
import json
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_iter18 import index_cells
from audit_iter20 import compare
from summarize import load


REF = "ITER29_ref"
OPTIONS = {"svd_dims": 0, "top_values": 0, "by_group": False, "residual": False}
TRIALS = {
    "ITER29_svd16": {"svd_dims": 16},
    "ITER29_svd32": {"svd_dims": 32},
    "ITER29_top50": {"top_values": 50},
    "ITER29_top100": {"top_values": 100},
    "ITER29_bygroup": {"by_group": True},
    "ITER29_residual": {"residual": True},
}
METRICS = ("total", "ndcg_cold", "dec_sub_cold", "ndcg_strat", "dec_sub_warm")
MATCHED = {
    "svd32_vs_16": ("ITER29_svd32", "ITER29_svd16"),
    "top100_vs_50": ("ITER29_top100", "ITER29_top50"),
}


def verify(ref, historical, trials, overrides):
    if ref["summary"] != historical["summary"] or ref["versions"] != historical["versions"]:
        raise ValueError("需要 Claude 复核：ITER29_ref 未精确复现 ITER18_ref 的摘要和环境")
    config = ref["config"]
    if any(config["text"][key] != value for key, value in OPTIONS.items()):
        raise ValueError("ITER29_ref 的文本开关与基准不一致")
    index_cells(ref)
    for name, result in trials.items():
        index_cells(result)
        expected = dict(config, text=dict(config["text"], **overrides[name]))
        if (result["config"] != expected or result["git_commit"] != ref["git_commit"]
                or result["versions"] != ref["versions"]):
            raise ValueError("%s 的配置、环境或来源与矩阵不一致" % name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    ref = load(REF)
    trials = {name: load(name) for name in TRIALS}
    verify(ref, load("ITER18_ref"), trials, TRIALS)
    if args.verify_only:
        print("基准 summary 完全复现，六组候选配置与环境核对通过")
        return
    all_results = {REF: ref, **trials}
    comparisons = {name: compare(result, ref, METRICS) for name, result in trials.items()}
    order = sorted(trials, key=lambda name: comparisons[name]["total"]["delta"], reverse=True)
    print(json.dumps({
        "source": ref["git_commit"],
        "versions": ref["versions"],
        "summaries": {name: r["summary"] for name, r in all_results.items()},
        "seconds": {name: mean(row["seconds"] for row in r["results"]) for name, r in all_results.items()},
        "comparisons": comparisons,
        "order": order,
        "effective": [name for name in order if comparisons[name]["total"]["verdict"] == "effective"],
        "matched": {label: compare(trials[more], trials[less], METRICS)
                    for label, (more, less) in MATCHED.items()},
    }, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
