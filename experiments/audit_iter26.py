#!/usr/bin/env python3
"""复核新店排序权重矩阵及相同种子的配对结果。"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_iter18 import index_cells
from audit_iter20 import compare
from summarize import load


REF = "ITER26_ref"
WEIGHTS = {f"ITER26_wcold_{code}": weight for code, weight in (
    ("03", 0.3), ("06", 0.6), ("07", 0.7), ("08", 0.8), ("10", 1.0),
)}
METRICS = ("total", "ndcg_cold", "ndcg_strat", "ndcg_part")
UNCHANGED = ("dec_score", "avg_loss", "dec_sub_cold", "dec_sub_warm")


def verify(ref, trials, historical):
    if ref["summary"] != historical["summary"] or ref["versions"] != historical["versions"]:
        raise ValueError("需要 Claude 复核：ITER26_ref 未精确复现 ITER18_ref")
    config = ref["config"]
    if config["rank_weight"] != 0.5 or config["rank_weight_cold"] is not None:
        raise ValueError("ITER26_ref 的排序权重与预期基准不同")

    base = index_cells(ref)
    for name, trial in trials.items():
        expected = dict(config, rank_weight_cold=WEIGHTS[name])
        if (trial["config"] != expected or trial["versions"] != ref["versions"]
                or trial["git_commit"] != ref["git_commit"]):
            raise ValueError("%s 的配置、环境或来源与矩阵不一致" % name)
        for cell, row in index_cells(trial).items():
            for metric in UNCHANGED:
                if row[metric] != base[cell][metric]:
                    raise ValueError("需要 Claude 复核：%s %s 的 %s 改变" % (name, cell, metric))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    ref = load(REF)
    trials = {name: load(name) for name in WEIGHTS}
    verify(ref, trials, load("ITER18_ref"))
    if args.verify_only:
        print("基准摘要精确复现，100 个候选单元的 4 项决策指标逐值相同")
        return
    comparisons = {name: compare(trial, ref, METRICS) for name, trial in trials.items()}
    order = sorted(trials, key=lambda name: comparisons[name]["total"]["delta"], reverse=True)
    print(json.dumps({
        "source": ref["git_commit"],
        "versions": ref["versions"],
        "summaries": {r["tag"]: r["summary"] for r in (ref, *trials.values())},
        "comparisons": comparisons,
        "order": order,
        "effective": [name for name in order if comparisons[name]["total"]["verdict"] == "effective"],
    }, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
