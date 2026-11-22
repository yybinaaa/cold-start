"""A/P 配对消融：只测试站内参照价有无，评估全托管新店决策代价。"""
import os
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

from pathlib import Path
from copy import deepcopy
import json

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_iter13 import FOLDS, RESULTS, SEEDS, load_predictions, load_source
from validate import ROOT, SCENARIO_WEIGHT, ev, git_commit, lib_versions, make_split, official_metrics
from coldstart.data import load_package
from coldstart.features import build_features
import numpy as np
import pandas as pd


SOURCES = {"A": "price_none", "P": "price_presence"}
FLAG = "has_price_ref"
PRICE_VALUES = {"log_price", "price_pct_cate", "log_price_rel_cate", "price_pct_group"}


def verify_configs(a, p):
    if a["git_commit"] != p["git_commit"]:
        raise ValueError("A/P 源模型的代码版本不一致")
    cfg = deepcopy(p["config"])
    cfg["feature_groups"].remove("price")
    if set(cfg["drop_features"]) != PRICE_VALUES:
        raise ValueError("P 必须只保留参照价有无")
    cfg["drop_features"] = []
    if cfg != a["config"]:
        raise ValueError("A/P 存在价格标记以外的配置差别")


def verify_features(train, test, aux, lag, configs):
    control, trial = [build_features(train, test, aux, dict(configs[x], seed=SEEDS[0]), test_hist_lag=lag)
                      for x in SOURCES]
    a_tr, a_y, a_te, a_cat = control
    p_tr, p_y, p_te, p_cat = trial
    for a, p, items in ((a_tr, p_tr, train), (a_te, p_te, test)):
        pd.testing.assert_frame_equal(a, p.drop(columns=FLAG), check_exact=True)
        np.testing.assert_array_equal(p[FLAG].to_numpy(), items[FLAG].astype(int).to_numpy())
    if a_cat != p_cat or not np.array_equal(a_y, p_y):
        raise ValueError("A/P 的类别列或训练标签不一致")
    return len(a_tr.columns), len(p_tr.columns)


def full_cold_cost(pred, cohort):
    truth = cohort["tier"]
    decision = pred.loc[cohort.index, "decision"]
    sa = truth.isin(["S", "A"])
    cd = truth.isin(["C", "D"])
    allow = decision.eq("放行")
    costs = np.array([ev.COST[t, d] for t, d in zip(truth, decision)])
    false_reject = sa & ~allow
    false_allow = cd & allow
    total = float(costs.sum() / len(cohort))
    official = ev.eval_decision(truth.to_dict(), decision.to_dict(), pred["score"].to_dict())[0]
    if total != official or costs[false_reject | false_allow | truth.eq("B")].sum() != costs.sum():
        raise ValueError("全托管新店代价分解未与官方代价对齐")
    return {
        "n": len(cohort), "n_sa": int(sa.sum()), "n_cd": int(cd.sum()),
        "n_with_ref": int(cohort[FLAG].eq("1").sum()),
        "false_reject_count": int(false_reject.sum()), "false_allow_count": int(false_allow.sum()),
        "false_reject_cost": float(costs[false_reject].sum() / len(cohort)),
        "false_allow_cost": float(costs[false_allow].sum() / len(cohort)),
        "avoidable_cost": float(costs[false_reject | false_allow].sum() / len(cohort)),
        "b_cost": float(costs[truth.eq("B")].sum() / len(cohort)),
        "avg_loss": total, "allow_rate": float(allow.mean()),
    }


def main():
    cells = {(seed, sc, batch) for seed in SEEDS for sc in SCENARIO_WEIGHT for batch in FOLDS}
    versions = lib_versions()
    sources = {name: load_source(source, cells, versions) for name, source in SOURCES.items()}
    verify_configs(sources["A"][0], sources["P"][0])
    configs = {name: data[0]["config"] for name, data in sources.items()}
    pkg = load_package(ROOT)
    rows = {name: [] for name in sources}
    feature_audit = []
    for sc in SCENARIO_WEIGHT:
        for batch in FOLDS:
            train, test, truth, aux, lag = make_split(pkg, batch, sc)
            n_a, n_p = verify_features(train, test, aux, lag, configs)
            feature_audit.append({"scenario": sc, "val_batch": batch, "columns_A": n_a, "columns_P": n_p})
            cohort = test[test["fulfillment_mode"].eq("全托管")
                          & ~test["shop_id"].isin(train["shop_id"])].set_index("item_id")
            cohort = cohort.assign(tier=cohort.index.map(truth))
            for seed in SEEDS:
                for name, source in SOURCES.items():
                    pred = load_predictions(source, seed, sc, batch, test["item_id"].tolist())
                    metrics = official_metrics(pred.reset_index(), truth, test, train)
                    cached = sources[name][1][seed, sc, batch]
                    for key in ("total", "ndcg_strat", "ndcg_cold", "dec_score", "avg_loss", "allow_rate"):
                        if metrics[key] != cached[key]:
                            raise ValueError("来源预测未复现正式指标：%s %s" % (name, key))
                    cost = full_cold_cost(pred, cohort)
                    rows[name].append({"seed": seed, "scenario": sc, "val_batch": batch, **metrics,
                                       **{"full_cold_" + k: v for k, v in cost.items()}})
    for name in SOURCES:
        previous = sources[name][0]
        tag = "ITER14_" + name
        result = {
            "tag": tag, "method": "matched_decision_audit", "git_commit": git_commit(), "backend": "lightgbm",
            "versions": versions, "folds": list(FOLDS), "scenarios": list(SCENARIO_WEIGHT),
            "seeds": list(SEEDS), "source_tag": previous["tag"], "source_commit": previous["git_commit"],
            "feature_audit_seed": SEEDS[0], "feature_audit": feature_audit,
            "summary": previous["summary"], "results": rows[name],
        }
        with (RESULTS / (tag + ".json")).open("w", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")


if __name__ == "__main__":
    main()
