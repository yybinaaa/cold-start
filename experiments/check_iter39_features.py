"""Check ITER-39 features on the official time splits, without fitting prediction models."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from validate import ROOT, load_package, make_config, make_split
from coldstart.data import batch_num
from coldstart.features import (GAIN_VEC, TIER_TO_Y, build_features, oof_folds, shop_type_keys,
                                shop_type_label_features)


def check_equal(a, b, fields):
    pd.testing.assert_frame_equal(a[fields].reset_index(drop=True), b[fields].reset_index(drop=True),
                                  check_exact=True)


def check_safety(pkg, cfg):
    train, test, _, aux, _ = make_split(pkg, "B05", "public")
    # Deliberately retain B04 in the supplied training table while requesting the hidden-run lag.
    lag = 1
    x0, y, te0, _ = build_features(train, test, aux, cfg, test_hist_lag=lag)
    b = batch_num(train["listing_batch"]).values
    outside = b == 4
    rng = np.random.default_rng(39)
    changed = train.copy()
    changed.loc[outside, "tier"] = rng.permutation(train.loc[outside, "tier"].values)
    tr, _, te, _ = build_features(changed, test, aux, cfg, test_hist_lag=lag)
    knn = [name for name in x0 if name.startswith(("s2s_", "i2i_"))]
    check_equal(x0, tr, knn)
    check_equal(te0, te, knn)

    peer_cols = [name for name in x0 if name.startswith("st_peer_")] + ["st_level"]
    history = aux["shop_hist"].copy()
    later = batch_num(history["batch"]).values > 4
    history.loc[later, ["hit_rate_band", "gmv_band", "cum_sku"]] = ["95-100%", "10", "999"]
    tr, _, te, _ = build_features(train, test, dict(aux, shop_hist=history), cfg, test_hist_lag=lag)
    check_equal(x0, tr, peer_cols)
    check_equal(te0, te, peer_cols)

    folds = oof_folds(train, y, cfg)
    keys = shop_type_keys(train, cfg["st_key"])
    all_rows = np.ones(len(y), dtype=bool)
    for ref, hold in folds:
        altered = y.copy()
        altered[hold] = (altered[hold] + 1) % len(GAIN_VEC)
        first = shop_type_label_features(keys, train["shop_id"].values, y, [(ref, hold)], all_rows, cfg)
        second = shop_type_label_features(keys, train["shop_id"].values, altered, [(ref, hold)], all_rows, cfg)
        pd.testing.assert_frame_equal(first.loc[hold], second.loc[hold], check_exact=True)
    print("[OK] 批次、隔批和同类店铺 OOF 自身标签检查", flush=True)

    known = train.loc[b < 4, "shop_id"].value_counts()
    ranked = known[known.index.isin(test.loc[te0["st_peer_n"] >= cfg["st_min_shops"], "shop_id"])]
    candidate = ranked.index[0]
    own_train, own_test = train["shop_id"] == candidate, test["shop_id"] == candidate
    changed = train.copy()
    changed.loc[own_train, "tier"] = "S"
    history = aux["shop_hist"].copy()
    history.loc[history["shop_id"] == candidate, ["hit_rate_band", "gmv_band", "cum_sku"]] = ["95-100%", "10", "999"]
    tr, _, te, _ = build_features(changed, test, dict(aux, shop_hist=history), cfg, test_hist_lag=lag)
    check_equal(x0.loc[own_train], tr.loc[own_train], knn + peer_cols)
    check_equal(te0.loc[own_test], te.loc[own_test], knn + peer_cols)
    print("[OK] 查询店标签与查询店自身历史均已排除", flush=True)

    tr, _, te, _ = build_features(train, test, aux, cfg, test_hist_lag=lag)
    assert x0.to_numpy().tobytes() == tr.to_numpy().tobytes(), "train features differ across identical runs"
    assert te0.to_numpy().tobytes() == te.to_numpy().tobytes(), "test features differ across identical runs"
    print("[OK] 相同输入的训练、测试特征逐字节一致", flush=True)


def check_coverage_and_scan(pkg, cfg):
    print("\n| 场景折 | 用途 | 批次 | s2s 覆盖 | i2i 覆盖 | 同类 ≥ 3 |")
    print("|---|---|---|---:|---:|---:|")
    scans = []
    for scene in ("public", "hidden"):
        for fold in ("B04", "B05"):
            train, test, truth, aux, lag = make_split(pkg, fold, scene)
            xtr, _, xte, _ = build_features(train, test, aux, cfg, test_hist_lag=lag)
            for title, X, rows in (("训练", xtr, train), ("测试", xte, test)):
                for batch in sorted(rows["listing_batch"].unique()):
                    r = X[rows["listing_batch"].values == batch]
                    print("| %s %s | %s | %s | %.1f%% | %.1f%% | %.1f%% |" % (
                        scene, fold, title, batch, 100 * r["s2s_gain"].notna().mean(), 100 * r["i2i_gain"].notna().mean(),
                        100 * (r["st_peer_n"] >= 3).mean()), flush=True)
            if scene == "public":
                cold = ~test["shop_id"].isin(train["shop_id"]).values
                actual = GAIN_VEC[[TIER_TO_Y[truth[i]] for i in test["item_id"]]]
                rho = spearmanr(xte.loc[cold, "s2s_gain"], actual[cold], nan_policy="omit").statistic
                coverage = (xte.loc[cold, "st_peer_n"] >= 3).mean()
                scans.append((fold, rho, coverage))
    print("\n| public 新店池 | s2s_gain Spearman | 同类 ≥ 3 覆盖 |\n|---|---:|---:|")
    for fold, rho, coverage in scans:
        print("| %s | %+.4f | %.2f%% |" % (fold, rho, 100 * coverage), flush=True)
    for fold, rho, coverage in scans:
        if not 0.60 <= rho <= 0.90 or coverage < 0.97:
            raise AssertionError("%s 扫描未复现约 +0.75 的强正相关或 ≥97%% 覆盖：rho=%.4f, coverage=%.4f" % (
                fold, rho, coverage))
    print("[OK] 批次覆盖与 B04 / B05 新店扫描符合方案", flush=True)


def main():
    cfg = make_config({"feature_groups": ["shop_hist", "shop_knn", "item_knn", "shop_type"], "seed": 1})
    pkg = load_package(Path(ROOT))
    check_safety(pkg, cfg)
    check_coverage_and_scan(pkg, cfg)


if __name__ == "__main__":
    main()
