#!/usr/bin/env python3
"""验收 ITER-18 的复现、配对消融和 B05 决策代价诊断。"""
import argparse
import json
import sys
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import load, metric_by_seed
from validate import ROOT, SCENARIO_WEIGHT, ev, make_split, official_metrics
from coldstart.data import load_package
import numpy as np
import pandas as pd


ROOT = Path(ROOT)
FOLDS = ("B04", "B05")
SEEDS = (1, 2, 3, 4, 5)
CELLS = {(s, sc, b) for s in SEEDS for sc in SCENARIO_WEIGHT for b in FOLDS}
GROUPS = ("item", "price", "attr_text", "shop_snapshot", "shop_hist",
          "category_trend", "batch_context", "target_enc")
DROPPED = {"has_price_ref": ["has_price_ref"], "price_numeric":
           ["log_price", "price_pct_cate", "log_price_rel_cate", "price_pct_group"]}
KEYS = (*GROUPS, *DROPPED)
METRICS = ("total", "ndcg_cold", "auc_sa_cold", "dec_sub_cold",
           "ndcg_strat", "auc_sa_warm", "dec_sub_warm")
FLOOR = 0.001
REF = "ITER18_ref"


def index_cells(result):
    rows = result["results"]
    cells = {(r["seed"], r["scenario"], r["val_batch"]): r for r in rows}
    if (result["backend"] != "lightgbm" or result["seeds"] != list(SEEDS)
            or len(rows) != len(CELLS) or set(cells) != CELLS):
        raise ValueError("%s 的后端、种子或场景折不完整" % result["tag"])
    return cells


def verify_matrix(ref, trials):
    if ref["summary"] != load("ITER16_rank_cold_mask")["summary"]:
        raise ValueError("需要 Claude 复核：ITER18_ref 的 summary 未复现 ITER16_rank_cold_mask")
    config = ref["config"]
    if (config["rank_cold_price_mode"] != "mask_new" or config["cold_price_mode"] != "keep"
            or config["price_ref"] != "asof" or config["drop_features"]):
        raise ValueError("基准未使用 ITER-17 新默认")
    for name, result in trials.items():
        expected = dict(config)
        if name in GROUPS:
            expected["feature_groups"] = [g for g in config["feature_groups"] if g != name]
        else:
            expected["drop_features"] = DROPPED[name]
        if (result["git_commit"] != ref["git_commit"] or result["versions"] != ref["versions"]
                or result["config"] != expected):
            raise ValueError("%s 的配置、环境或来源不匹配" % result["tag"])


def verdict(delta, gate, positives, hidden):
    if delta >= gate and positives == len(SEEDS) and hidden >= 0:
        return "effective"
    if delta <= -gate and positives == 0 and hidden <= 0:
        return "harmful"
    return "flat"


def compare(keep, remove, floor):
    a, b = index_cells(keep), index_cells(remove)
    out = {}
    for metric in METRICS:
        ka, kb = metric_by_seed(keep, metric), metric_by_seed(remove, metric)
        values = {str(s): ka[str(s)] - kb[str(s)] for s in SEEDS}
        delta, sd = mean(values.values()), stdev(values.values())
        fold = {
            sc + "_" + batch: mean(a[s, sc, batch][metric] - b[s, sc, batch][metric] for s in SEEDS)
            for sc in SCENARIO_WEIGHT for batch in FOLDS
        }
        hidden = mean(fold["hidden_" + batch] for batch in FOLDS)
        gate = max(2 * sd / sqrt(len(SEEDS)), floor)
        positives = sum(x > 0 for x in values.values())
        out[metric] = {
            "delta": delta, "sd": sd, "gate": gate, "positive": positives,
            "negative": sum(x < 0 for x in values.values()), "hidden": hidden,
            "verdict": verdict(delta, gate, positives, hidden),
            "verdict_at_001": verdict(delta, max(2 * sd / sqrt(len(SEEDS)), FLOOR), positives, hidden),
            "folds": fold, "by_seed": values,
        }
    return out


def load_prediction(tag, seed, scenario, batch, items):
    path = ROOT / "experiments" / "preds" / ("%s_s%d_%s_%s.csv" % (tag, seed, scenario, batch))
    pred = pd.read_csv(path, dtype={"item_id": str}, float_precision="round_trip").set_index("item_id")
    ids = items.index
    if (not pred.index.is_unique or set(pred.index) != set(ids)
            or not pred["score"].between(0, 1).all()
            or not pred["decision"].isin(["放行", "驳回"]).all()):
        raise ValueError("预测与验证商品不匹配：%s" % path.name)
    return pred.loc[ids]


def cost_split(cohort, pred, expected, age):
    truth = cohort["tier"]
    decision = pred.loc[cohort.index, "decision"]
    floor = ev.floor_decisions(cohort.reset_index().to_dict("records"))
    loss = np.array([ev.COST[t, d] for t, d in zip(truth, decision)])
    sa = truth.isin(["S", "A"]) & decision.eq("驳回")
    cd = truth.isin(["C", "D"]) & decision.eq("放行")
    fixed = truth.eq("B")
    allow_rate = float(decision.eq("放行").mean())
    avg_loss, _, _, anchors, floor_loss, _, _ = ev.eval_decision(
        truth.to_dict(), decision.to_dict(), pred["score"].to_dict(), floor)
    if (loss[sa | cd | fixed].sum() != loss.sum() or avg_loss != float(loss.mean())
            or avg_loss != expected["avg_loss_" + age]
            or allow_rate != expected["allow_rate_" + age]):
        raise ValueError("聚合成本与验证指标不一致：%s / %s / %s" %
                         (expected["scenario"], expected["val_batch"], age))
    return {
        "n": len(cohort), "avg_loss": avg_loss, "allow_rate": allow_rate,
        "floor_loss": floor_loss, "floor_allow": mean(d == "放行" for d in floor.values()),
        "best_loss": anchors[2], "false_reject": float(loss[sa].sum() / len(cohort)),
        "false_allow": float(loss[cd].sum() / len(cohort)), "b_loss": float(loss[fixed].sum() / len(cohort)),
    }


def aggregate_cost(rows, age, scenarios, batches):
    keys = ("avg_loss", "allow_rate", "floor_loss", "floor_allow",
            "best_loss", "false_reject", "false_allow", "b_loss")
    return {k: sum(weight * mean(r[k] for r in rows if r["age"] == age and r["scenario"] == sc
                                 and r["val_batch"] in batches) for sc, weight in scenarios.items())
            for k in keys}


def cost_diagnostics(ref, harmed):
    records = {tag: [] for tag in (REF, *harmed)}
    indices = {tag: index_cells(result) for tag, result in ((REF, ref), *harmed.items())}
    pkg = load_package(ROOT)
    for sc in SCENARIO_WEIGHT:
        for batch in FOLDS:
            train, test, truth, _, _ = make_split(pkg, batch, sc)
            items = test.set_index("item_id")
            items["tier"] = items.index.map(truth)
            cold = ~items["shop_id"].isin(train["shop_id"])
            cohorts = {"cold": items[cold], "warm": items[~cold]}
            for s in SEEDS:
                for tag in (records if batch == "B05" else (REF,)):
                    pred = load_prediction(tag, s, sc, batch, items)
                    for age, cohort in cohorts.items():
                        result = cost_split(cohort, pred, indices[tag][s, sc, batch], age)
                        records[tag].append(dict(result, seed=s, scenario=sc, val_batch=batch, age=age))
    slices = {age: aggregate_cost(records[REF], age, SCENARIO_WEIGHT, FOLDS)
              for age in ("cold", "warm")}
    b05 = {age: aggregate_cost(records[REF], age, SCENARIO_WEIGHT, ("B05",))
           for age in ("cold", "warm")}
    comparisons = {}
    for tag in harmed:
        comparisons[tag] = {}
        for sc in SCENARIO_WEIGHT:
            result = {}
            for age in ("cold", "warm"):
                before = aggregate_cost(records[REF], age, {sc: 1}, ("B05",))
                after = aggregate_cost(records[tag], age, {sc: 1}, ("B05",))
                result[age] = {k: after[k] - before[k] for k in before}
            comparisons[tag][sc] = result
    return {"reference": slices, "b05_reference": b05, "b05_without_minus_reference": comparisons}, records


def selfcheck_scores(paths):
    train, test, truth, _, _ = make_split(load_package(ROOT), "B05", "public")
    scores = []
    for path in paths:
        if ev.strict_validate(str(path), truth):
            raise ValueError("B05 自检预测未通过严格格式检查")
        pred = pd.read_csv(path, dtype={"item_id": str}, float_precision="round_trip")
        values = official_metrics(pred, truth, test, train)
        scores.append({key: values[key] for key in ("total", "ndcg_cold", "ndcg_strat", "dec_score", "avg_loss")})
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-costs", action="store_true", help="从本地预测核对成本并追加至基准 JSON")
    parser.add_argument("--selfcheck-pred", action="append", type=Path, default=[],
                        help="复算 B05 自检预测，可重复传入旧版和新版 val1.csv")
    args = parser.parse_args()
    ref = load(REF)
    trials = {key: load("ITER18_no_" + key) for key in KEYS}
    verify_matrix(ref, trials)
    matrix = {key: compare(ref, trial, FLOOR) for key, trial in trials.items()}
    old = load("ITER09_ref")
    historical = {g: compare(old, load("ITER09_no_" + g), .005) for g in GROUPS}
    report = {
        "source": ref["git_commit"], "versions": ref["versions"], "summary": ref["summary"],
        "comparisons": matrix, "historical": historical,
        "price_alone": {
            "has_price_ref": compare(trials["price_numeric"], trials["price"], FLOOR),
            "price_numeric": compare(trials["has_price_ref"], trials["price"], FLOOR),
        },
    }
    if args.record_costs:
        harmed = {trial["tag"]: trial for key, trial in trials.items()
                  if matrix[key]["total"]["verdict"] == "harmful"}
        report["costs"], cost_records = cost_diagnostics(ref, harmed)
        ref["posthoc_cost_diagnostics"] = {"rows": cost_records, "summary": report["costs"]}
        (ROOT / "experiments" / "results" / (REF + ".json")).write_text(
            json.dumps(ref, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.selfcheck_pred:
        report["selfcheck_b05"] = selfcheck_scores(args.selfcheck_pred)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
