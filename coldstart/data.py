"""数据读取与防穿越 join。

所有表一律按字符串读入（keep_default_na=False → 缺失为空串），再显式转数值，
保证 pandas 2.2.3（官方）与更新版本行为一致。
"""
import os

import numpy as np
import pandas as pd

TIERS = ["S", "A", "B", "C", "D"]
GAIN = {"S": 15, "A": 7, "B": 3, "C": 1, "D": 0}
COST_ALLOW = {"S": 0, "A": 0, "B": 2, "C": 3, "D": 4}
COST_REJECT = {"S": 12, "A": 8, "B": 2, "C": 0, "D": 0}


def read_str_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def load_data_dir(data_dir):
    """按终评 data-dir 约定读取；只读该目录，不碰其它路径。"""
    d = {}
    d["train"] = read_str_csv(os.path.join(data_dir, "train.csv"))
    d["test"] = read_str_csv(os.path.join(data_dir, "test.csv"))
    d["shop"] = read_str_csv(os.path.join(data_dir, "shop.csv"))
    d["shop_hist"] = read_str_csv(os.path.join(data_dir, "shop_hist_monthly.csv"))
    d["cat_trend"] = read_str_csv(os.path.join(data_dir, "category_trend.csv"))
    return d


def load_package(src_dir):
    """读赛题包原始文件（实验脚本用）：train 全量 + 辅助表，不含 test。"""
    d = {}
    d["train"] = read_str_csv(os.path.join(src_dir, "train.csv"))
    d["shop"] = read_str_csv(os.path.join(src_dir, "shop.csv"))
    d["shop_hist"] = read_str_csv(os.path.join(src_dir, "shop_hist_monthly.csv"))
    d["cat_trend"] = read_str_csv(os.path.join(src_dir, "category_trend.csv"))
    return d


# ---------------------------------------------------------------- 批次工具
def batch_num(s):
    """'B05' → 5；空串 → NaN。"""
    return pd.to_numeric(pd.Series(s, dtype=object).astype(str).str[1:], errors="coerce")


def batch_name(n):
    return "B%02d" % int(n)


def to_num(s):
    return pd.to_numeric(pd.Series(s, dtype=object).replace("", np.nan), errors="coerce")


# ---------------------------------------------------------------- 防穿越 join
def parse_hit_rate(s):
    """'05-10%' → 0.075（区间中点）；'无历史' / 空 → NaN。"""
    s = pd.Series(s, dtype=object).astype(str)
    lo = pd.to_numeric(s.str.extract(r"^(\d+)-")[0], errors="coerce")
    hi = pd.to_numeric(s.str.extract(r"-(\d+)%")[0], errors="coerce")
    return ((lo + hi) / 2.0 / 100.0).astype(float)


def join_shop_hist(items, shop_hist, extra_lag):
    """给每件商品挂上店铺历史快照。

    规则：listing_batch = Bk 的商品取 shop_hist 中 batch = B(k - extra_lag) 的行。
    shop_hist 的 batch = m 行表示"进入批次 m 之前"的状态，所以 extra_lag = 0 已严格不含本批次；
    extra_lag 只会让历史更旧，永远不会取到 batch > Bk 的行（防穿越由构造保证）。
    extra_lag 可以是标量或与 items 等长的数组。
    """
    k = batch_num(items["listing_batch"].values).values
    lag = np.broadcast_to(np.asarray(extra_lag, dtype=float), k.shape)
    target = k - lag
    hb = batch_num(shop_hist["batch"].values).values
    h = pd.DataFrame({
        "shop_id": shop_hist["shop_id"].values,
        "_hb": hb,
        "cum_sku": to_num(shop_hist["cum_sku"].values).values,
        "hit_rate": parse_hit_rate(shop_hist["hit_rate_band"].values).values,
        "gmv_band": to_num(shop_hist["gmv_band"].values).values,
    })
    key = pd.DataFrame({"shop_id": items["shop_id"].values, "_hb": target})
    out = key.merge(h, on=["shop_id", "_hb"], how="left")
    assert len(out) == len(items)
    # 断言：取到的历史行批次 <= 商品上架批次
    got = out["_hb"].values
    ok = np.isnan(got) | (got <= k)
    assert ok.all(), "shop_hist 时间穿越"
    out.loc[out["cum_sku"].isna(), ["cum_sku", "gmv_band"]] = 0.0
    return out[["cum_sku", "hit_rate", "gmv_band"]].reset_index(drop=True)


def _latest_peer_types(shop, batch, peer_key, cutoff):
    levels = list(peer_key.columns)
    profiles = peer_key.assign(shop_id=shop, _batch=batch)
    profiles = profiles.loc[profiles["_batch"] <= cutoff]
    latest = profiles.groupby("shop_id")["_batch"].transform("max")
    profiles = profiles.loc[profiles["_batch"] == latest]
    # When a shop has multiple snapshots in its latest batch, use the modal type.
    types = profiles.groupby(["shop_id"] + levels).size().rename("_count").reset_index()
    types = types.sort_values(["_count"] + levels, ascending=[False] + [True] * len(levels))
    return types.drop_duplicates("shop_id")[["shop_id"] + levels]


def join_peer_hist(items, shop_hist, peer_key, extra_lag, min_shops):
    """Join peer shop snapshots at the same cutoff as join_shop_hist, excluding the query shop."""
    b = batch_num(items["listing_batch"].values).values
    cutoff = b - np.broadcast_to(np.asarray(extra_lag, dtype=float), b.shape)
    assert (np.isnan(cutoff) | (cutoff <= b)).all(), "peer shop_hist 时间穿越"
    shop = items["shop_id"].values
    hb = batch_num(shop_hist["batch"].values).values
    hit = parse_hit_rate(shop_hist["hit_rate_band"].values).values
    # The band midpoint is an integer in half-percent units. Use exact sums before excluding self.
    hist = pd.DataFrame({"shop_id": shop_hist["shop_id"].values, "_hb": hb,
                         "_n": 1, "_hit": np.nan_to_num(np.rint(hit * 200.0)).astype(np.int64),
                         "_hits": np.isfinite(hit).astype(np.int64),
                         "_gmv": to_num(shop_hist["gmv_band"].values).fillna(0).astype(np.int64),
                         "_cum": to_num(shop_hist["cum_sku"].values).fillna(0).astype(np.int64)})
    hist = hist[hist["_cum"] > 0]
    fields = ["_n", "_hit", "_hits", "_gmv", "_cum"]
    levels = list(peer_key.columns)
    out = np.full((len(items), 5), np.nan)
    out[:, 3:] = 0.0
    for batch in np.unique(b[np.isfinite(b)]):
        profiles = _latest_peer_types(shop, b, peer_key, batch)
        for hbatch in np.unique(cutoff[(b == batch) & np.isfinite(cutoff)]):
            rows = np.flatnonzero((b == batch) & (cutoff == hbatch))
            active = hist[hist["_hb"] == hbatch].merge(profiles, on="shop_id", validate="one_to_one")
            if active.empty:
                continue
            assert (active["_hb"] <= batch).all(), "peer shop_hist 时间穿越"
            self_rows = active.set_index("shop_id").reindex(shop[rows])
            self_stats = self_rows[fields].fillna(0).to_numpy(dtype=np.int64)
            unassigned = np.ones(len(rows), dtype=bool)
            for i in reversed(range(len(levels))):
                level = levels[i]
                values = peer_key[level].values[rows]
                totals = active.groupby(level)[fields].sum().reindex(values).fillna(0).to_numpy(dtype=np.int64)
                totals -= np.where((self_rows[level].values == values)[:, None], self_stats, 0)
                counts = totals[:, 0]
                good = unassigned & (counts >= min_shops)
                use = unassigned if i == 0 else good
                out[rows[use], 3] = counts[use]
                out[rows[use], 4] = i
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[rows[good], 0] = totals[good, 1] / (200.0 * totals[good, 2])
                    out[rows[good], 1] = totals[good, 3] / counts[good]
                    out[rows[good], 2] = np.log1p(totals[good, 4] / counts[good])
                unassigned &= ~use
    return pd.DataFrame(out, columns=("st_peer_hit", "st_peer_gmv", "st_peer_cum", "st_peer_n", "st_level"))


def join_cat_trend(items, cat_trend):
    """类目趋势：demand_index 只用 batch <= Bk 的行；supply_count 用 batch = Bk 的当期行。"""
    k = batch_num(items["listing_batch"].values).values
    ct = pd.DataFrame({
        "cate_code": cat_trend["cate_code"].values,
        "_b": batch_num(cat_trend["batch"].values).values,
        "demand": to_num(cat_trend["demand_index"].values).values,
        "supply": to_num(cat_trend["supply_count"].values).values,
    })
    base = pd.DataFrame({"cate_code": items["cate_code"].values, "_k": k})
    cur = base.merge(ct.rename(columns={"_b": "_k"}), on=["cate_code", "_k"], how="left")
    prev = base.assign(_k=base["_k"] - 1).merge(
        ct.rename(columns={"_b": "_k"}), on=["cate_code", "_k"], how="left")
    out = pd.DataFrame(index=range(len(items)))
    out["demand_index"] = cur["demand"].values
    out["demand_prev"] = prev["demand"].values
    out["demand_delta"] = out["demand_index"] - out["demand_prev"]
    out["log_supply"] = np.log1p(cur["supply"].values)
    # 历史均值：对每个 (cate, k) 取 batch <= k 的 demand 均值
    piv = ct.pivot_table(index="cate_code", columns="_b", values="demand", aggfunc="first")
    piv = piv.reindex(columns=sorted(piv.columns))
    cum_mean = piv.T.expanding().mean().T  # 列 b 的值 = batch <= b 的均值
    cum_mean.columns = [float(c) for c in cum_mean.columns]
    long = cum_mean.reset_index().melt(id_vars="cate_code", var_name="_k",
                                       value_name="demand_hist_mean")
    long["_k"] = long["_k"].astype(float)
    hm = base.merge(long, on=["cate_code", "_k"], how="left")
    out["demand_hist_mean"] = hm["demand_hist_mean"].values
    # 本批供给在全部类目里的分位（同批次横向比较，不受绝对量级影响）
    sup_rank = ct.assign(r=ct.groupby("_b")["supply"].rank(pct=True))[["cate_code", "_b", "r"]]
    sr = base.merge(sup_rank.rename(columns={"_b": "_k"}), on=["cate_code", "_k"], how="left")
    out["supply_pct"] = sr["r"].values
    return out


def join_cat_ratio(items, cat_trend):
    """ITER-38：类目需求 / 供给比 = log1p(demand_index) − log1p(supply_count)，两者都取 batch = Bk 的当期行
    （demand_index 只用 batch <= Bk，这里取 = Bk；supply_count 本就是当期口径）。

    supply_count 只做同批相对比较（data_dictionary：只能在同一类目 / 同一批次的相对比较中使用），
    所以另给 dem_per_sup_pct = 该比值在本批全部类目里的分位。B01 的 demand_index 为空（观测起点），
    比值与分位都保留缺失，不填 0。
    """
    k = batch_num(items["listing_batch"].values).values
    ct = pd.DataFrame({
        "cate_code": cat_trend["cate_code"].values,
        "_k": batch_num(cat_trend["batch"].values).values,
    })
    ct["dps"] = (np.log1p(to_num(cat_trend["demand_index"].values).values)
                 - np.log1p(to_num(cat_trend["supply_count"].values).values))
    ct["dps_pct"] = ct.groupby("_k")["dps"].rank(pct=True)
    base = pd.DataFrame({"cate_code": items["cate_code"].values, "_k": k})
    cur = base.merge(ct, on=["cate_code", "_k"], how="left")
    out = pd.DataFrame(index=range(len(items)))
    out["dem_per_sup"] = cur["dps"].values
    out["dem_per_sup_pct"] = cur["dps_pct"].values
    return out
