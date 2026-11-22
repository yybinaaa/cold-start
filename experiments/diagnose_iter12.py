"""汇总缺失覆盖度、同层标签差和配对预测分组表现。只写聚合结果。"""
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_iter12 import MATRIX, ROOT
from validate import SCENARIO_WEIGHT, ev, lib_versions, make_split
from coldstart.data import GAIN, TIERS, load_package, read_str_csv, to_num
from coldstart.features import SCORE_BAND_LO
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RESULTS = ROOT / "experiments" / "results"
PREDS = ROOT / "experiments" / "preds"
SIGNALS = ("score_missing", "price_missing", "attr_missing", "complete_flag")
SEEDS = [1, 2, 3, 4, 5]
FOLDS = ("B04", "B05")


def flags(items):
    return pd.DataFrame({
        "score_missing": items["score_band"].map(SCORE_BAND_LO).isna(),
        "price_missing": to_num(items["price"]).isna(),
        "attr_missing": to_num(items["n_attr_rows"]).lt(0),
        "complete_flag": to_num(items["is_complete"]).eq(-1),
    }, index=items.index)


def input_audit(train, public):
    items = pd.concat([train, public], ignore_index=True)
    state = flags(items)
    rows = items[["listing_batch", "fulfillment_mode", "cate_group", "shop_main_cate", "shop_id"]].join(state)
    grouped = {}
    for keys in (["listing_batch"], ["listing_batch", "fulfillment_mode"],
                 ["listing_batch", "cate_group"], ["listing_batch", "shop_main_cate"],
                 ["listing_batch", "cate_group", "fulfillment_mode"]):
        group = rows.groupby(keys, dropna=False)
        grouped["_".join(keys)] = group[list(SIGNALS)].mean().assign(n=group.size()).reset_index().to_dict("records")

    shops = []
    for scope, frame in [("B01-B06", rows)] + list(rows.groupby("listing_batch")):
        for mode, sub in [("all", frame)] + list(frame.groupby("fulfillment_mode")):
            rates = sub.groupby("shop_id")[list(SIGNALS)].mean()
            for signal in SIGNALS:
                rate = rates[signal]
                shops.append({"scope": scope, "mode": mode, "signal": signal, "n_shops": len(rate),
                              "all_missing": int(rate.eq(1).sum()), "all_observed": int(rate.eq(0).sum()),
                              "mixed": int(rate.between(0, 1, inclusive="neither").sum()),
                              "shop_rate_p10_p50_p90": rate.quantile([.1, .5, .9]).tolist()})

    first_score = rows[~rows.score_missing].groupby("shop_id")["listing_batch"].min()
    missing_score = rows[rows.score_missing]
    observed_batch = missing_score["shop_id"].map(first_score).astype("string")
    current_batch = missing_score["listing_batch"].astype("string")
    return {
        "n": len(rows),
        "missing_counts": {signal: int(state[signal].sum()) for signal in SIGNALS},
        "encoding_mismatches": {
            "price_vs_has_price_ref": int(state.price_missing.ne(items["has_price_ref"].eq("0")).sum()),
            "attr_rows_vs_types": int(state.attr_missing.ne(to_num(items["n_attr_types"]).lt(0)).sum()),
            "attr_rows_vs_text": int(state.attr_missing.ne(items["attr_vals"].eq("")).sum()),
            "attr_rows_vs_mode": int(state.attr_missing.ne(items["fulfillment_mode"].ne("全托管")).sum()),
            "score_vs_documented_miss": int(state.score_missing.ne(items["score_band"].eq("miss")).sum()),
        },
        "score_missing_at_shop": {
            "never_observed": int(observed_batch.isna().sum()),
            "first_observed_earlier": int(observed_batch.lt(current_batch).sum()),
            "first_observed_same_batch": int(observed_batch.eq(current_batch).sum()),
            "first_observed_later": int(observed_batch.gt(current_batch).sum()),
        },
        "rates": grouped, "shops": shops,
    }


def label_profile(items):
    tier = items["tier"]
    counts = tier.value_counts().reindex(TIERS, fill_value=0)
    return {**{name: int(n) for name, n in counts.items()}, "n": len(items)}


def matched_label_gap(items, signal, keys, min_each):
    """同一层的缺失/有值差，按两组样本量的调和权重合并。"""
    weighted = np.zeros(len(TIERS))
    support = np.zeros(2, dtype=int)
    n_strata, total_weight = 0, 0.0
    for _, group in items.groupby(keys, dropna=False):
        present, missing = group[~group[signal]], group[group[signal]]
        n0, n1 = len(present), len(missing)
        if min(n0, n1) < min_each:
            continue
        weight = n0 * n1 / (n0 + n1)
        gap = (missing["tier"].value_counts(normalize=True).reindex(TIERS, fill_value=0)
               - present["tier"].value_counts(normalize=True).reindex(TIERS, fill_value=0))
        weighted += weight * gap.to_numpy()
        support += [n0, n1]
        n_strata += 1
        total_weight += weight
    return {
        "n_strata": n_strata, "n_present": int(support[0]), "n_missing": int(support[1]),
        "tier_gaps_missing_minus_present": dict(zip(TIERS, (weighted / total_weight).tolist()))
        if total_weight else None,
    }


def build_cells(pkg):
    cells, conditional = {}, []
    for sc in SCENARIO_WEIGHT:
        for batch in FOLDS:
            train, test, truth, _, _ = make_split(pkg, batch, sc)
            data = test.join(flags(test))
            data["tier"] = data["item_id"].map(truth)
            data["age"] = np.where(data["shop_id"].isin(train["shop_id"]), "warm", "cold")
            cells[sc, batch] = data
            for signal in SIGNALS:
                for mode, group in data.groupby("fulfillment_mode"):
                    profiles = []
                    for age, sub in [("all", group)] + list(group.groupby("age")):
                        profiles.append({"age": age, "observed": label_profile(sub[~sub[signal]]),
                                         "missing": label_profile(sub[sub[signal]])})
                    conditional.append({
                        "scenario": sc, "batch": batch, "signal": signal, "mode": mode, "profiles": profiles,
                        "within_cate_age": matched_label_gap(group, signal, ["cate_group", "age"], 10),
                        "within_leaf_cate_age": matched_label_gap(group, signal, ["cate_code", "age"], 10),
                        "within_same_shop": matched_label_gap(group, signal, ["shop_id"], 1),
                    })
    return cells, conditional


def cohort_templates(data):
    axes = [("all", data)]
    axes += [("age:" + k, g) for k, g in data.groupby("age")]
    axes += [("mode:" + k, g) for k, g in data.groupby("fulfillment_mode")]
    out = {}
    for signal in SIGNALS:
        for axis, group in axes if signal in SIGNALS[:2] else axes[:1]:
            for status in ("missing", "observed"):
                sub = group[group[signal].eq(status == "missing")].set_index("item_id")
                if sub.empty:
                    continue
                tier = sub["tier"]
                floor_dec = np.where(sub["fulfillment_mode"].eq("全托管"), "放行", "驳回")
                truth = tier.to_dict()
                out[signal, axis, status] = {
                    "ids": sub.index, "truth": truth, "sa": tier.isin(["S", "A"]).to_numpy(),
                    "cd": tier.isin(["C", "D"]).to_numpy(),
                    "cost_allow": tier.map({t: ev.COST[t, "放行"] for t in TIERS}).to_numpy(),
                    "cost_reject": tier.map({t: ev.COST[t, "驳回"] for t in TIERS}).to_numpy(),
                    "floor_loss": float(np.mean([ev.COST[t, d] for t, d in zip(tier, floor_dec)])),
                    "best_loss": ev.loss_anchors(truth)[2], "rand": ev.expected_ndcg(truth),
                }
    return out


def cohort_metrics(pred, info):
    ids = info["ids"]
    sub = pred.loc[ids]
    score = sub["score"].to_numpy()
    allow = sub["decision"].eq("放行").to_numpy()
    loss = np.where(allow, info["cost_allow"], info["cost_reject"])
    mean_loss = float(loss.mean())
    span = info["floor_loss"] - info["best_loss"]
    sa = info["sa"]
    # 统一使用官方增益和同分规则，但这是子池诊断，不能加总为官方分。
    order = sub.sort_values(["score", "item_id"], ascending=[False, True]).index
    ndcg = ev.ndcg_at_k(order, info["truth"])
    return {
        "n": len(sub), "n_sa": int(sa.sum()),
        "ndcg_adj": ev.to_adj(ndcg, info["rand"]) if info["rand"] < 1.0 - 1e-9 and any(
            GAIN[t] > 0 for t in info["truth"].values()) else None,
        "auc_sa": float(roc_auc_score(sa, score)) if 0 < sa.sum() < len(sa) else None,
        "avg_loss": mean_loss, "allow_rate": float(allow.mean()),
        "dec_sub": (info["floor_loss"] - mean_loss) / span if span > 1e-9 else None,
        "false_allow_cost": float(np.where(allow & info["cd"], loss, 0).mean()),
        "false_reject_cost": float(np.where(~allow & sa, loss, 0).mean()),
    }


def prediction_diagnostics(cells):
    templates = {key: cohort_templates(data) for key, data in cells.items()}
    all_results = {}
    for name in MATRIX:
        tag = "ITER12_" + name
        official = json.loads((RESULTS / (tag + ".json")).read_text(encoding="utf-8"))
        expected = {(seed, sc, batch) for seed in SEEDS for sc, batch in cells}
        metrics = {(m["seed"], m["scenario"], m["val_batch"]): m for m in official["results"]}
        if (official["backend"] != "lightgbm" or set(metrics) != expected
                or len(official["results"]) != len(expected)):
            raise ValueError("验证结果不完整：%s" % tag)
        records = []
        for sc, batch in cells:
            for seed in SEEDS:
                path = PREDS / ("%s_s%d_%s_%s.csv" % (tag, seed, sc, batch))
                pred = pd.read_csv(path, dtype={"item_id": str}).set_index("item_id")
                ids = cells[sc, batch]["item_id"]
                if (not pred.index.is_unique or set(pred.index) != set(ids)
                        or not pred["decision"].isin(["放行", "驳回"]).all()
                        or not pred["score"].between(0, 1).all()):
                    raise ValueError("预测文件校验失败：%s" % path.name)
                partition = []
                for (signal, axis, status), info in templates[sc, batch].items():
                    measured = cohort_metrics(pred, info)
                    records.append({"scenario": sc, "batch": batch, "seed": seed, "signal": signal,
                                    "axis": axis, "status": status, **measured})
                    if signal == "score_missing" and axis == "all":
                        partition.append(measured)
                raw = metrics[seed, sc, batch]
                for metric in ("avg_loss", "allow_rate"):
                    pooled = sum(x["n"] * x[metric] for x in partition) / len(ids)
                    if not np.isclose(pooled, raw[metric], rtol=0, atol=1e-12):
                        raise ValueError("分组汇总与验证结果不一致：%s %s" % (path.name, metric))
        all_results[name] = records
    return all_results


def paired_slices(results):
    keys = ["scenario", "batch", "seed", "signal", "axis", "status"]
    metrics = ["ndcg_adj", "auc_sa", "avg_loss", "false_allow_cost", "false_reject_cost"]
    matches = [(x, "ref") for x in MATRIX if x != "ref"]
    matches += [("score_presence", "score_none"), ("ref", "score_presence"),
                ("price_presence", "price_none"), ("ref", "price_presence")]
    tables = {name: pd.DataFrame(rows).set_index(keys) for name, rows in results.items()}
    out = {}
    for trial, control in matches:
        a, b = tables[trial], tables[control]
        if not a.index.equals(b.index) or not a["n"].equals(b["n"]):
            raise ValueError("分组配对样本不一致：%s / %s" % (trial, control))
        delta = (a[metrics] - b[metrics]).reset_index()
        rows = []
        for (signal, axis, status), cohort in delta.groupby(keys[3:]):
            for metric in metrics:
                valid = cohort.dropna(subset=[metric])
                if len(valid) != len(SEEDS) * len(FOLDS) * len(SCENARIO_WEIGHT):
                    continue
                by_seed = valid.groupby(["seed", "scenario"])[metric].mean().unstack()
                combined = by_seed.mul(SCENARIO_WEIGHT).sum(axis=1)
                rows.append({"signal": signal, "axis": axis, "status": status, "metric": metric,
                             "delta": float(combined.mean()), "seed_sd": float(combined.std()),
                             "positive_seeds": int(combined.gt(0).sum()),
                             "zero_seeds": int(combined.eq(0).sum()),
                             "hidden_delta": float(by_seed["hidden"].mean())})
        out[trial + "_vs_" + control] = rows
    return out


def main():
    pkg = load_package(ROOT)
    public = read_str_csv(ROOT / "test_public.csv")
    cells, conditional = build_cells(pkg)
    scores = prediction_diagnostics(cells)
    result = {"backend": "lightgbm", "versions": lib_versions(),
              "summary": {"configs": len(scores), "validation_cells": len(scores) * len(cells) * len(SEEDS)},
              "input_audit": input_audit(pkg["train"], public), "conditional_labels": conditional,
              "prediction_slices": scores, "paired_slices": paired_slices(scores)}
    data = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    (RESULTS / "ITER12_diagnostics.json").write_text(data + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
