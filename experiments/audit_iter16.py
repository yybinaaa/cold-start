#!/usr/bin/env python3
"""验收 ITER-16 的固定验证矩阵，并输出配对、场景折及置空覆盖诊断。"""
import json
import sys
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import hidden_paired, load, metric_by_seed, paired
from validate import ROOT, SCENARIO_WEIGHT, make_split
from coldstart.data import load_package
from coldstart.features import no_hist_rows
import numpy as np
import pandas as pd


FOLDS = ("B04", "B05")
SEEDS = (1, 2, 3, 4, 5)
REF = "ITER16_ref"
TRIALS = {
    "ITER16_rank_cold_mask": {"rank_cold_price_mode": "mask_new"},
    "ITER16_cold_mask_new": {"cold_price_mode": "mask_new"},
    "ITER16_te_hpr3": {"te_extra_keys": ["smc_fm_hpr", "cg_fm_hpr", "cate_hpr"]},
}
DECISION_METRICS = (
    "dec_score", "avg_loss", "dec_sub_cold", "dec_sub_warm",
    "dec_raw", "allow_rate", "avg_loss_cold", "avg_loss_warm",
)
REPORT_METRICS = ("total", "ndcg_cold", "ndcg_strat", "dec_score",
                  "dec_sub_cold", "dec_sub_warm", "avg_loss_cold", "avg_loss_warm")
EXPECTED_CELLS = {(s, sc, b) for s in SEEDS for sc in SCENARIO_WEIGHT for b in FOLDS}


def index_cells(r):
    rows = r["results"]
    cells = {(m["seed"], m["scenario"], m["val_batch"]): m for m in rows}
    if (r["backend"] != "lightgbm" or r["seeds"] != list(SEEDS)
            or len(rows) != len(EXPECTED_CELLS) or set(cells) != EXPECTED_CELLS):
        raise ValueError("%s 的后端、种子或场景折不完整" % r["tag"])
    return cells


def verify_runs(ref, results):
    cells = {tag: index_cells(r) for tag, r in results.items()}
    if ref["summary"] != load("ITER11_asof")["summary"]:
        raise ValueError("ITER16_ref 的 summary 与 ITER11_asof 不一致")
    for tag, overrides in TRIALS.items():
        r = results[tag]
        if (r["git_commit"] != ref["git_commit"] or r["versions"] != ref["versions"]
                or r["config"] != dict(ref["config"], **overrides)):
            raise ValueError("%s 的来源、环境或配置与预期不符" % tag)
    for cell in sorted(EXPECTED_CELLS):
        base, rank = cells[REF][cell], cells["ITER16_rank_cold_mask"][cell]
        for metric in DECISION_METRICS:
            if base[metric] != rank[metric]:
                raise ValueError("需要 Claude 复核：%s %s 决策不一致，%r != %r"
                                 % (cell, metric, base[metric], rank[metric]))
    return cells


def metric_delta(r, ref, metric):
    a, b = metric_by_seed(r, metric), metric_by_seed(ref, metric)
    values = [a[str(i)] - b[str(i)] for i in SEEDS]
    return {"delta": mean(values), "sd": stdev(values),
            "positive": sum(v > 0 for v in values), "negative": sum(v < 0 for v in values)}


def compare(r, ref, cases, base):
    delta, sd, positive, n = paired(r, ref)
    hidden = hidden_paired(r, ref)
    gate = max(2 * sd / sqrt(n), 0.005)
    negative = sum(value < ref["summary"]["combined_by_seed"][seed]
                   for seed, value in r["summary"]["combined_by_seed"].items())
    if delta >= gate and positive == n and hidden >= 0:
        verdict = "effective"
    elif delta <= -gate and negative == n and hidden <= 0:
        verdict = "harmful"
    else:
        verdict = "flat"
    by_fold = {}
    for sc in SCENARIO_WEIGHT:
        for batch in FOLDS:
            by_fold[sc + "_" + batch] = {
                m: mean(cases[s, sc, batch][m] - base[s, sc, batch][m] for s in SEEDS)
                for m in REPORT_METRICS
            }
    return {
        "combined_delta": float(delta), "combined_sd": float(sd), "gate": float(gate),
        "positive": positive, "negative": int(negative), "hidden_delta": hidden, "verdict": verdict,
        "metrics": {m: metric_delta(r, ref, m) for m in REPORT_METRICS},
        "folds": by_fold,
    }


def mask_coverage(config):
    pkg = load_package(ROOT)
    coverage = {}
    for sc in SCENARIO_WEIGHT:
        for batch in FOLDS:
            train, test, _, aux, lag = make_split(pkg, batch, sc)
            n_train = len(train)
            items = pd.concat([train[["shop_id", "listing_batch"]], test[["shop_id", "listing_batch"]]],
                              ignore_index=True)
            lags = np.r_[np.full(n_train, config["train_hist_lag"]), np.full(len(test), lag)]
            mask = no_hist_rows(items, aux, lags)
            mask_train, mask_test = mask[:n_train], mask[n_train:]
            cold = ~test["shop_id"].isin(train["shop_id"]).to_numpy()
            coverage[sc + "_" + batch] = {
                "mask_train": int(mask_train.sum()), "mask_test": int(mask_test.sum()),
                "cold_test": int(cold.sum()), "intersection": int((mask_test & cold).sum()),
                "masked_price_train": int((mask_train & train["has_price_ref"].eq("1").to_numpy()).sum()),
                "masked_price_test": int((mask_test & test["has_price_ref"].eq("1").to_numpy()).sum()),
            }
    return coverage


def main():
    results = {tag: load(tag) for tag in (REF, *TRIALS)}
    ref = results[REF]
    cells = verify_runs(ref, results)
    report = {
        "source": ref["git_commit"], "versions": ref["versions"],
        "checked_decision_cells": len(cells[REF]), "exact_decision_metrics": list(DECISION_METRICS),
        "summaries": {tag: r["summary"] for tag, r in results.items()},
        "comparisons": {tag: compare(results[tag], ref, cells[tag], cells[REF]) for tag in TRIALS},
        "mask_coverage": mask_coverage(ref["config"]),
    }
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
