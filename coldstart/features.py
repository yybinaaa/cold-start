"""特征构造。

分组见 config.FEATURE_GROUPS。约定：
  - 只用上架当日可得的信息；shop_hist / category_trend 通过 data.join_* 严格按批次截止；
  - 用到训练标签的特征（目标编码、文本概率）在训练集上一律 OOF，测试集用全量训练拟合；
  - 不对 shop_id / supplier_id 做目标编码（它们与新店无关，且 supplier 与 shop 一一对应）；
  - 用到 test 的只有无标签统计（价格分位、本批次计数），README §7 明确允许。
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .data import GAIN, TIERS, batch_num, join_cat_ratio, join_cat_trend, join_peer_hist, join_shop_hist, to_num

TIER_TO_Y = {t: i for i, t in enumerate(TIERS)}
GAIN_VEC = np.array([GAIN[t] for t in TIERS], dtype=float)

LOW_CARD_CATS = ["cate_group", "fulfillment_mode", "supplier_region", "shop_main_cate"]
SCORE_BAND_LO = {"1.0-1.5": 1.0, "1.5-2.0": 1.5, "2.0-2.5": 2.0, "2.5-3.0": 2.5, "3.0-3.5": 3.0,
                 "3.5-4.0": 3.5, "4.0-4.5": 4.0, "4.5-5.0": 4.5, "5.0-5.5": 5.0}
SHOP_LEVEL = {"头部商家": 3.0, "腰部商家": 2.0, "尾部商家": 1.0}
SUPPLIER_LAYER = {"SMB": 0.0, "KA": 1.0, "SKA": 2.0}


def _tokens(s):
    return [t.strip() for t in s.split("；") if t.strip()]


def _band_int(s):
    s = pd.Series(s, dtype=object).astype(str)
    return pd.to_numeric(s.str.extract(r"^b(\d+)$")[0], errors="coerce")


def _flag(s):
    v = to_num(s)
    return v.where(v >= 0)  # -1 = 未知 → NaN


def _folds(y, n_folds, seed, groups=None):
    """OOF 切分。groups=None → 分层随机 K 折；否则同组样本落在同一折（组到折的分配由 seed 打乱）。"""
    if groups is None:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return list(skf.split(np.zeros(len(y)), y))
    uniq = np.array(sorted(set(groups)))
    perm = np.random.RandomState(seed).permutation(len(uniq))
    fold_of = dict(zip(uniq[perm], np.arange(len(uniq)) % n_folds))
    f = np.array([fold_of[g] for g in groups])
    idx = np.arange(len(y))
    return [(idx[f != k], idx[f == k]) for k in range(n_folds)]


def oof_folds(train, y, cfg):
    """按 cfg['oof_scheme'] 生成 OOF 切分（目标编码与文本共用）。

    random            : 分层随机 K 折（ITER-00 / ITER-01 默认）
    group_shop_batch  : 同店同批次的商品同折——OOF 时看不到"兄弟商品"，更接近测试情形
    group_shop        : 同店商品同折——OOF 全部按新店处理，偏悲观
    """
    scheme = cfg["oof_scheme"]
    if scheme == "random":
        return _folds(y, cfg["oof_folds"], cfg["seed"])
    if scheme == "group_shop_batch":
        g = (train["shop_id"] + "|" + train["listing_batch"]).values
    elif scheme == "group_shop":
        g = train["shop_id"].values
    else:
        raise ValueError("未知 oof_scheme: %s" % scheme)
    return _folds(y, cfg["oof_folds"], cfg["seed"], groups=g)


# ---------------------------------------------------------------- 按批次截止的价格参照（ITER-10）
def _asof_price_stats(tmp, bnum):
    """对批次 Bk 的商品，只用 listing_batch ≤ Bk 的商品（train+test 无标签特征）做参照。

    返回 (类目内价格分位, 类目中位价, 类目组内价格分位)，口径与 all 模式的 rank(pct=True) / median 相同，
    只是参照集合按批次截止。价格缺失的商品分位为 NaN。
    """
    n = len(tmp)
    pct_c, med_c, pct_g = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for k in sorted(set(bnum[~np.isnan(bnum)].tolist())):
        ref = bnum <= k
        idx = np.where(bnum == k)[0]
        sub = tmp[ref]
        sel = (bnum == k)[ref]
        pct_c[idx] = sub.groupby("cate")["p"].rank(pct=True).values[sel]
        med_c[idx] = sub.groupby("cate")["p"].transform("median").values[sel]
        pct_g[idx] = sub.groupby("cg")["p"].rank(pct=True).values[sel]
    return pct_c, med_c, pct_g


def _asof_shop_price(shop, cate, price, bnum):
    """店铺价格定位：同店、listing_batch ≤ Bk 的有价商品（含本批次、含自身）的统计。

    价格缺失（无站内比价）是结构性的、不可从商品自身插补；但约一半价格缺失商品所在的店铺
    有其他带价格的商品，店铺整体的价格定位可以作为补充信号。只用无标签特征、按批次截止。
    列：sp_n_priced / sp_share_priced / sp_logp_med / sp_rel_med / sp_rel_fill
    """
    n = len(price)
    out = {c: np.full(n, np.nan) for c in ("sp_n_priced", "sp_share_priced", "sp_logp_med",
                                           "sp_rel_med", "sp_rel_fill")}
    lp = np.log1p(price)
    for k in sorted(set(bnum[~np.isnan(bnum)].tolist())):
        ref = bnum <= k
        idx = np.where(bnum == k)[0]
        sub = pd.DataFrame({"shop": shop[ref], "cate": cate[ref], "lp": lp[ref]})
        sub["rel"] = sub["lp"] - sub.groupby("cate")["lp"].transform("median")
        g = sub.groupby("shop")
        stat = pd.DataFrame({
            "n_all": g.size(),
            "n_priced": g["lp"].count(),
            "lp_med": g["lp"].median(),
            "rel_med": g["rel"].median(),
        })
        rel_self = sub["rel"].values[(bnum == k)[ref]]
        s = stat.reindex(shop[idx])
        out["sp_n_priced"][idx] = s["n_priced"].values
        out["sp_share_priced"][idx] = (s["n_priced"] / s["n_all"]).values
        out["sp_logp_med"][idx] = s["lp_med"].values
        out["sp_rel_med"][idx] = s["rel_med"].values
        out["sp_rel_fill"][idx] = np.where(np.isnan(rel_self), s["rel_med"].values, rel_self)
    return pd.DataFrame(out)


# ITER-19：价格相对位置列的填补对象与方法
PRICE_FILL_COLS = ("price_pct_cate", "log_price_rel_cate", "price_pct_group")
PRICE_FILL_METHODS = ("median", "mean", "shop_mean", "p25", "p75", "cate_median")


def _asof_fill(values, shop, bnum, method, cate=None):
    """给缺失值一个按批次截止的填补值：批次 Bk 的商品只用 listing_batch ≤ Bk 的有值商品（无标签，README §7）。

    median / mean / p25 / p75：全体有值商品的中位数 / 平均数 / 25 分位 / 75 分位（ITER-23 加 p25、p75）；
    cate_median：同类目（cate_code）有值商品的中位数（ITER-23）；
    shop_mean：同店有值商品的平均数（含本批次）。
    cate_median / shop_mean 在同类目 / 同店没有有值商品时保持缺失。
    """
    v = np.asarray(values, dtype=float).copy()
    out = v.copy()
    for k in sorted(set(bnum[~np.isnan(bnum)].tolist())):
        idx = np.where((bnum == k) & np.isnan(v))[0]
        if len(idx) == 0:
            continue
        ref = (bnum <= k) & ~np.isnan(v)
        if not ref.any():
            continue
        if method == "median":
            out[idx] = np.median(v[ref])
        elif method == "mean":
            out[idx] = np.mean(v[ref])
        elif method == "p25":
            out[idx] = np.percentile(v[ref], 25)
        elif method == "p75":
            out[idx] = np.percentile(v[ref], 75)
        elif method == "cate_median":
            m = pd.Series(v[ref]).groupby(cate[ref]).median()
            out[idx] = pd.Series(cate[idx]).map(m).values
        else:
            m = pd.Series(v[ref]).groupby(shop[ref]).mean()
            out[idx] = pd.Series(shop[idx]).map(m).values
    return out


# ---------------------------------------------------------------- 目标编码
def _te_stats(keys, y, prior_gain, prior_sa, m):
    df = pd.DataFrame({"k": keys, "g": GAIN_VEC[y] / 15.0, "sa": (y <= 1).astype(float)})
    agg = df.groupby("k").agg(n=("g", "size"), g=("g", "sum"), sa=("sa", "sum"))
    agg["te_g"] = (agg["g"] + prior_gain * m) / (agg["n"] + m)
    agg["te_sa"] = (agg["sa"] + prior_sa * m) / (agg["n"] + m)
    return agg[["te_g", "te_sa", "n"]]


def target_encode(train_keys, y, test_keys, folds, m):
    """返回 (train_oof[n,3], test[n,3])，列 = 平滑期望增益 / 平滑 P(S+A) / log 样本数。"""
    prior_gain = float((GAIN_VEC[y] / 15.0).mean())
    prior_sa = float((y <= 1).mean())

    def apply(stats, keys):
        s = stats.reindex(keys)
        out = np.column_stack([
            s["te_g"].fillna(prior_gain).values,
            s["te_sa"].fillna(prior_sa).values,
            np.log1p(s["n"].fillna(0).values),
        ])
        return out

    tr = np.zeros((len(train_keys), 3))
    for fit_idx, oof_idx in folds:
        st = _te_stats(train_keys[fit_idx], y[fit_idx], prior_gain, prior_sa, m)
        tr[oof_idx] = apply(st, train_keys[oof_idx])
    te = apply(_te_stats(train_keys, y, prior_gain, prior_sa, m), test_keys)
    return tr, te


# ---------------------------------------------------------------- 文本
def text_probs(train_text, y, test_text, folds, cfg, train_group=None, test_group=None):
    """attr_vals → 5 档概率（OOF）。空文本 → NaN（让树走缺失分支）。

    ITER-28 text.by_group：传入 train_group / test_group（类目组）时，训练文本行 ≥ group_min_rows 的组
    用只在本组数据上训练的模型（同一套 OOF 折，取与本组的交集）覆盖全局模型的结果。
    """
    tcfg = cfg["text"]
    if train_group is not None:
        tr, te = text_probs(train_text, y, test_text, folds, cfg)
        tg, sg = np.asarray(train_group), np.asarray(test_group)
        has_tr = np.array([bool(t) for t in train_text])
        for g in sorted(set(tg[has_tr].tolist())):
            in_tr = np.where(tg == g)[0]
            if has_tr[in_tr].sum() < int(tcfg["group_min_rows"]):
                continue
            in_te = np.where(sg == g)[0]
            loc = np.full(len(tg), -1)
            loc[in_tr] = np.arange(len(in_tr))
            sub_folds = [(loc[f][loc[f] >= 0], loc[o][loc[o] >= 0]) for f, o in folds]
            if any(len(f) == 0 for f, _ in sub_folds):
                continue
            gtr, gte = text_probs([train_text[i] for i in in_tr], y[in_tr],
                                  [test_text[i] for i in in_te], sub_folds, cfg)
            ok = ~np.isnan(gtr[:, 0])
            tr[in_tr[ok]] = gtr[ok]
            if len(in_te):
                ok_te = ~np.isnan(gte[:, 0])
                te[in_te[ok_te]] = gte[ok_te]
        return tr, te
    has_tr = np.array([bool(t) for t in train_text])
    has_te = np.array([bool(t) for t in test_text])
    tr = np.full((len(train_text), len(TIERS)), np.nan)
    te = np.full((len(test_text), len(TIERS)), np.nan)

    analyzer = tcfg.get("analyzer", "token")

    def make_vecs():
        vecs = []
        if analyzer in ("token", "token_char"):
            vecs.append(TfidfVectorizer(tokenizer=_tokens, lowercase=False, token_pattern=None,
                                        min_df=tcfg["min_df"], sublinear_tf=True))
        if analyzer in ("char", "token_char"):
            vecs.append(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), lowercase=False,
                                        min_df=tcfg["char_min_df"], max_features=tcfg["char_max_features"],
                                        sublinear_tf=True))
        return vecs

    def transform(vecs, texts, fit=False):
        mats = [v.fit_transform(texts) if fit else v.transform(texts) for v in vecs]
        return mats[0] if len(mats) == 1 else sp.hstack(mats).tocsr()

    def fit(fit_rows):
        vecs = make_vecs()
        Xf = transform(vecs, [train_text[i] for i in fit_rows], fit=True)
        clf = LogisticRegression(C=tcfg["C"], max_iter=tcfg["max_iter"])
        clf.fit(Xf, y[fit_rows])
        return vecs, clf

    def predict(model, texts):
        vecs, clf = model
        P = np.zeros((len(texts), len(TIERS)))
        P[:, clf.classes_] = clf.predict_proba(transform(vecs, texts))
        return P

    te_rows = np.where(has_te)[0]
    te_texts = [test_text[i] for i in te_rows]
    fold_avg = cfg["text_test"] == "fold_avg"
    te_sum = np.zeros((len(te_rows), len(TIERS)))
    for fit_idx, oof_idx in folds:
        fit_rows = fit_idx[has_tr[fit_idx]]
        oof_rows = oof_idx[has_tr[oof_idx]]
        model = fit(fit_rows)
        if len(oof_rows):
            tr[oof_rows] = predict(model, [train_text[i] for i in oof_rows])
        if fold_avg and len(te_rows):
            te_sum += predict(model, te_texts)
    if len(te_rows):
        if fold_avg:
            # 测试集取 K 个折内模型的平均，与训练集 OOF 的"模型强度"一致
            te[te_rows] = te_sum / len(folds)
        else:
            te[te_rows] = predict(fit(np.where(has_tr)[0]), te_texts)
    return tr, te


def text_svd(train_text, test_text, cfg):
    """ITER-28：TF-IDF（与文本模型同一分词）→ TruncatedSVD k 维。只在训练文本行上拟合，测试行只做变换；
    空文本 → NaN。无标签，随机种子固定，结果确定。"""
    tcfg, k = cfg["text"], int(cfg["text"]["svd_dims"])
    has_tr = np.array([bool(t) for t in train_text])
    has_te = np.array([bool(t) for t in test_text])
    tr = np.full((len(train_text), k), np.nan)
    te = np.full((len(test_text), k), np.nan)
    vec = TfidfVectorizer(tokenizer=_tokens, lowercase=False, token_pattern=None,
                          min_df=tcfg["min_df"], sublinear_tf=True)
    Xf = vec.fit_transform([train_text[i] for i in np.where(has_tr)[0]])
    k_eff = min(k, Xf.shape[1] - 1)
    if k_eff < 1:
        return tr, te
    svd = TruncatedSVD(n_components=k_eff, algorithm="randomized", n_iter=5, random_state=int(cfg["seed"]))
    tr[has_tr, :k_eff] = svd.fit_transform(Xf)
    if has_te.any():
        te[has_te, :k_eff] = svd.transform(vec.transform([test_text[i] for i in np.where(has_te)[0]]))
    return tr, te


def text_top_values(train_text, test_text, k):
    """ITER-28：训练集里最高频的 k 个属性值（按出现商品数降序、同频按字符串）各做一列 0/1；
    没有属性的商品整行 NaN（缺失 ≠ 没有这个值）。词表只取自训练行，与 TF-IDF 词表同口径。"""
    from collections import Counter
    cnt = Counter()
    for t in train_text:
        cnt.update(set(_tokens(t)))
    vocab = [v for v, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]

    def enc(texts):
        M = np.full((len(texts), len(vocab)), np.nan)
        for i, t in enumerate(texts):
            if t:
                toks = set(_tokens(t))
                M[i] = [1.0 if v in toks else 0.0 for v in vocab]
        return M

    return enc(train_text), enc(test_text), len(vocab)


# ---------------------------------------------------------------- 主入口
# 价格组里的 4 个价格数值列（has_price_ref 不在内）——ITER-15 的 cold_price_mode / rank_cold_price_mode 置空的对象
PRICE_NUM_COLS = ("log_price", "price_pct_cate", "log_price_rel_cate", "price_pct_group")


def no_hist_rows(items, aux, lag, exclude_first_batch=True):
    """上架时店铺历史为空（cum_sku <= 0 或无快照行）的商品 = 新店商品。

    与 shop_hist 特征组同一个 join（data.join_shop_hist，只取 batch <= 上架批次的快照）、同一套滞后。
    exclude_first_batch：最早一批（B01）所有店铺都"没有历史"，那是时间起点的假象而非新店，不算。
    """
    nh = join_shop_hist(items, aux["shop_hist"], lag)["cum_sku"].values <= 0
    if exclude_first_batch:
        b = batch_num(items["listing_batch"].values).values
        nh = nh & (b > np.nanmin(b))
    return nh


def split_no_hist_rows(train, test, aux, train_hist_lag, test_hist_lag):
    """各自按训练和测试的批次滞后确定新店，只有训练侧排除最早批次。"""
    train_cold = no_hist_rows(train, aux, np.full(len(train), train_hist_lag, dtype=float))
    test_cold = no_hist_rows(test, aux, np.full(len(test), test_hist_lag, dtype=float),
                            exclude_first_batch=False)
    return train_cold, test_cold


def _attr_key(s):
    """属性原文的规范形：去重排序后的词集合（ITER-33 同款键）；空文本 → 空串。"""
    return "；".join(sorted(set(_tokens(s)))) if s else ""


def _past_counts(key_tr, b_tr, y_tr, key_te, b_te_cut):
    """按键统计"更早批次"训练商品的 5 档计数（ITER-33）。

    训练行：同键、批次 < 本行批次的训练商品（本行和同批兄弟商品都不算）；
    测试行：同键、批次 < b_te_cut 的训练商品（b_te_cut = 测试批次 − test_hist_lag，
    公开 / 隐藏场景和终评下都等于全部训练商品）。空键（""）不参与。
    返回 {"tr": (总计数, 最近一个有记录批次的计数, 有记录的批次数), "te": 同上}，计数为 (n, 5)。
    """
    key_tr = np.asarray(key_tr, dtype=object)
    key_te = np.asarray(key_te, dtype=object)
    keys = pd.Index(sorted(set(k for k in key_tr.tolist() if k)))
    k_tr = keys.get_indexer(key_tr)
    k_te = keys.get_indexer(key_te)
    k_tr[key_tr == ""] = -1
    k_te[key_te == ""] = -1
    nb = int(max(np.max(b_tr), np.max(b_te_cut))) + 2
    cnt = np.zeros((max(len(keys), 1), nb, 5))
    ok = k_tr >= 0
    np.add.at(cnt, (k_tr[ok], b_tr[ok].astype(int), y_tr[ok]), 1.0)
    cum = np.cumsum(cnt, axis=1)                      # cum[:, b] = 批次 <= b
    has = cnt.sum(axis=2) > 0
    cum_nb = np.cumsum(has, axis=1)

    def lookup(kidx, cut):
        cut = np.asarray(cut, dtype=int)
        n = len(kidx)
        tot, last, nbat = np.zeros((n, 5)), np.zeros((n, 5)), np.zeros(n)
        sel = (kidx >= 0) & (cut >= 1)
        c = np.clip(cut - 1, 0, nb - 1)
        tot[sel] = cum[kidx[sel], c[sel]]
        nbat[sel] = cum_nb[kidx[sel], c[sel]]
        for b in range(nb):                            # 最近一个 < cut 且有记录的批次
            m = sel & (b < cut)
            m[m] = has[kidx[m], b]
            last[m] = cnt[kidx[m], b]
        return tot, last, nbat

    return {"tr": lookup(k_tr, b_tr), "te": lookup(k_te, b_te_cut)}


def _tier_stats(cnt, prefix, prior, shrink=2.0):
    """5 档计数 → 件数、平均增益、收缩后的平均增益、S/A、B、C/D、D 占比；没有记录时为 NaN（件数为 0）。"""
    n = cnt.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        inv = np.where(n > 0, 1.0 / np.maximum(n, 1.0), np.nan)
        g = cnt @ GAIN_VEC
        return {
            prefix + "_n": n,
            prefix + "_gain": g * inv,
            prefix + "_gain_shrunk": np.where(n > 0, (g + prior * shrink) / (n + shrink), np.nan),
            prefix + "_sa": (cnt[:, 0] + cnt[:, 1]) * inv,
            prefix + "_b": cnt[:, 2] * inv,
            prefix + "_cd": (cnt[:, 3] + cnt[:, 4]) * inv,
            prefix + "_d": cnt[:, 4] * inv,
        }


SHOP_KNN_SNAPSHOT = ["shop_level", "supplier_layer", "score_band", "onsale_band", "follow_band", "supplier_region",
                     "shop_main_cate", "is_old_shop", "is_fashion_shop", "is_quality_shop", "is_potential_shop",
                     "is_kol_shop", "is_mid_price_shop"]


def _neighbor_windows(bnum, n_tr, folds, mode, lag):
    b_tr = bnum[:n_tr]
    if mode == "oof":
        yield from folds
    else:
        for batch in np.unique(b_tr):
            yield np.flatnonzero(b_tr < batch), np.flatnonzero(b_tr == batch)
    test_batches = bnum[n_tr:]
    for batch in np.unique(test_batches):
        yield np.flatnonzero(b_tr < batch - lag), n_tr + np.flatnonzero(test_batches == batch)


def _top_positive(similarity, k):
    """Similarity descending; ties keep the original candidate order."""
    positions = np.flatnonzero(similarity > 0.0)
    if len(positions) > k:
        cut = np.partition(similarity[positions], -k)[-k]
        higher = positions[similarity[positions] > cut]
        tied = positions[similarity[positions] == cut]
        positions = np.r_[higher, tied[:k - len(higher)]]
    return positions[np.lexsort((positions, -similarity[positions]))]


def _shop_profiles(snap, mix, shop, bnum, rows):
    stores = shop[rows]
    latest = pd.Series(bnum[rows]).groupby(stores).transform("max").values
    last = bnum[rows] == latest
    snapshot = snap.iloc[rows[last]].groupby(stores[last], sort=True).mean()
    if mix is not None:
        assortment = mix.iloc[rows].groupby(stores, sort=True).mean().reindex(snapshot.index)
        vectors = np.column_stack([snapshot.values, assortment.values])
    else:
        vectors = snapshot.values
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return snapshot.index.values, vectors


def shop_neighbor_features(allx, bnum, y, windows, cfg):
    """Query each shop's same-batch profile against earlier or held-out shop histories."""
    shop = allx["shop_id"].values
    snap = pd.get_dummies(allx[SHOP_KNN_SNAPSHOT], dtype=float)
    mix = None
    if cfg["s2s_vec"] == "mix":
        mix = pd.get_dummies(allx[["cate_group", "fulfillment_mode"]], dtype=float)
        mix["price_coverage"] = (allx["has_price_ref"] == "1").astype(float)
        attrs = to_num(allx["n_attr_types"]).where(lambda x: x >= 0)
        mix["attribute_mean"] = ((attrs - 3.0) / 3.0).fillna(0.0)
    cols = ["s2s_gain", "s2s_sim_mean"]
    if cfg["s2s_output"] == "tiers":
        cols.extend(["s2s_p_" + t for t in TIERS] + ["s2s_p_sa"])
    out = np.full((len(allx), len(cols)), np.nan)
    shrink = cfg["te_smoothing"]
    for ref, hold in windows:
        if not len(ref):
            continue
        ref_shops, rv = _shop_profiles(snap, mix, shop, bnum, ref)
        codes = np.searchsorted(ref_shops, shop[ref])
        counts = np.bincount(codes * len(TIERS) + y[ref], minlength=len(ref_shops) * len(TIERS))
        counts = counts.reshape(len(ref_shops), len(TIERS))
        pool_counts = counts.sum(axis=0)
        sizes = counts.sum(axis=1)
        for batch in np.unique(bnum[hold]):
            selected = hold[bnum[hold] == batch]
            shops, vec = _shop_profiles(snap, mix, shop, bnum, np.flatnonzero(bnum == batch))
            wanted, inverse = np.unique(shop[selected], return_inverse=True)
            vec = vec[np.searchsorted(shops, wanted)]
            scored = np.full((len(wanted), len(cols)), np.nan)
            locs = np.searchsorted(ref_shops, wanted)
            for start in range(0, len(wanted), 128):
                sim_block = vec[start:start + 128] @ rv.T
                for offset, sim in enumerate(sim_block):
                    q = start + offset
                    location = locs[q]
                    own = location < len(ref_shops) and wanted[q] == ref_shops[location]
                    if own and cfg["s2s_scope"] == "cold":
                        continue
                    prior_counts = pool_counts - counts[location] if own else pool_counts
                    if own:
                        sim[location] = -np.inf
                    nearest = _top_positive(sim, cfg["s2s_k"])
                    if not len(nearest):
                        continue
                    prior = prior_counts / prior_counts.sum()
                    weights = sim[nearest] * np.sqrt(sizes[nearest])
                    tiers = (counts[nearest] + shrink * prior) / (sizes[nearest, None] + shrink)
                    p = np.average(tiers, axis=0, weights=weights)
                    scored[q, :2] = [p @ GAIN_VEC, sim[nearest].mean()]
                    if cfg["s2s_output"] == "tiers":
                        scored[q, 2:] = np.r_[p, p[:2].sum()]
            out[selected] = scored[inverse]
    return pd.DataFrame(out, columns=cols)


def item_neighbor_features(allx, y, windows, cfg):
    shop = allx["shop_id"].values
    docs = ("C_" + allx["cate_code"] + " G_" + allx["cate_group"] + " F_" + allx["fulfillment_mode"]
            + " P_" + allx["has_price_ref"] + " " + allx["attr_vals"].map(lambda s: " ".join(_tokens(s)))).values
    out = np.full((len(allx), 3), np.nan)
    for ref, hold in windows:
        if len(ref) < 2 or not len(hold):
            continue
        vec = TfidfVectorizer(token_pattern=r"\S+", min_df=2, sublinear_tf=True)
        try:
            index = vec.fit_transform(docs[ref]).T.tocsr()
        except ValueError as error:
            if "After pruning, no terms remain" not in str(error):
                raise
            continue
        for start in range(0, len(hold), 128):
            rows = hold[start:start + 128]
            sims = (vec.transform(docs[rows]) @ index).tocsr()
            sims.sort_indices()
            for i, row in enumerate(rows):
                lo, hi = sims.indptr[i:i + 2]
                peers = ref[sims.indices[lo:hi]]
                sim = np.where(shop[peers] == shop[row], 0.0, sims.data[lo:hi])
                top = _top_positive(sim, cfg["i2i_k"])
                if not len(top):
                    continue
                weights, tiers = sim[top], y[peers[top]]
                out[row] = (np.average(GAIN_VEC[tiers], weights=weights),
                            np.average(tiers <= 1, weights=weights), weights.mean())
    return pd.DataFrame(out, columns=("i2i_gain", "i2i_p_sa", "i2i_sim_mean"))


def shop_type_keys(allx, key):
    keys = pd.DataFrame({"k0": allx["shop_main_cate"].values})
    keys["k1"] = keys["k0"] + "|" + allx["shop_level"].values
    if key == "k2":
        keys["k2"] = keys["k1"] + "|" + allx["supplier_layer"].values
    return keys


def shop_type_label_features(keys, shop, y, windows, ref_eligible, cfg):
    """Reuse target encoding with a prior fitted strictly within each reference fold."""
    out = np.full((len(keys), 4), np.nan)
    min_shops = cfg["st_min_shops"]
    for ref, hold in windows:
        ref = ref[ref_eligible[ref]]
        if not len(ref):
            continue
        out[hold] = [GAIN_VEC[y[ref]].mean() / 15.0, (y[ref] <= 1).mean(), 0, 0]
        remaining = hold
        for level in reversed(range(len(keys.columns))):
            values = keys.iloc[:, level].values
            distinct = pd.DataFrame({"key": values[ref], "shop": shop[ref]}).groupby("key")["shop"].nunique()
            good = distinct.reindex(values[remaining]).fillna(0).values >= min_shops
            rows = remaining[good]
            if len(rows):
                _, encoded = target_encode(values[ref], y[ref], values[rows], [], cfg["te_smoothing"])
                out[rows, :3] = encoded
                out[rows, 3] = level
            remaining = remaining[~good]
    return pd.DataFrame(out, columns=("st_lab_g", "st_lab_sa", "st_lab_logn", "st_level"))


def build_features(train, test, aux, cfg, test_hist_lag=0):
    """返回 Xtr, ytr, Xte, cat_cols（DataFrame 列顺序固定）。

    test_hist_lag：测试样本店铺历史额外滞后批次数。终评 / 公开集一律 0（沙箱 B07 行本就是 B05 末状态）；
    只有 experiments/validate.py 的"隐藏榜模拟"场景会传 1。
    """
    groups = set(cfg["feature_groups"])
    seed = cfg["seed"]
    y = train["tier"].map(TIER_TO_Y).values.astype(int)
    folds = oof_folds(train, y, cfg)
    n_tr = len(train)
    allx = pd.concat([train.drop(columns=["tier"]), test], ignore_index=True)
    is_tr = np.arange(len(allx)) < n_tr
    F = pd.DataFrame(index=allx.index)
    cat_cols = []

    if "item" in groups:
        for c in LOW_CARD_CATS:
            vocab = sorted(allx[c].unique())
            F["cat_" + c] = allx[c].map({v: i for i, v in enumerate(vocab)}).astype(float)
            cat_cols.append("cat_" + c)
        F["n_attr_rows"] = to_num(allx["n_attr_rows"]).where(lambda v: v >= 0).values
        F["n_attr_types"] = to_num(allx["n_attr_types"]).where(lambda v: v >= 0).values
        F["n_tokens"] = allx["attr_vals"].map(lambda s: len(_tokens(s)) if s else np.nan).values
        F["is_complete"] = to_num(allx["is_complete"]).values

    bnum = batch_num(allx["listing_batch"].values).values
    price = to_num(allx["price"]).values

    if "price" in groups:
        F["has_price_ref"] = to_num(allx["has_price_ref"]).values
        F["log_price"] = np.log1p(price)
        tmp = pd.DataFrame({"cate": allx["cate_code"].values, "p": price,
                            "cg": allx["cate_group"].values})
        if cfg["price_ref"] == "asof":
            pct_c, med, pct_g = _asof_price_stats(tmp, bnum)
            F["price_pct_cate"] = pct_c
            F["log_price_rel_cate"] = np.log1p(price) - np.log1p(med)
            F["price_pct_group"] = pct_g
        else:  # all：ITER-09 及以前的行为，逐位保留
            F["price_pct_cate"] = tmp.groupby("cate")["p"].rank(pct=True).values
            med = tmp.groupby("cate")["p"].transform("median").values
            F["log_price_rel_cate"] = np.log1p(price) - np.log1p(med)
            F["price_pct_group"] = tmp.groupby("cg")["p"].rank(pct=True).values

    if "price" in groups and cfg.get("price_fill_cols"):
        # ITER-19：只填补价格相对位置列（has_price_ref 保留，模型仍知道哪些是填补的）。
        # 在新店置空之前做：cold_price_mode / rank_cold_price_mode 仍会把新店的这些列重新置空。
        # price_fill_scope=warm：只填有历史店铺的商品，新店商品保持缺失（新店定义同 no_hist_rows）。
        keep_nan = None
        if cfg.get("price_fill_scope", "all") == "warm":
            lag_pf = np.where(is_tr, cfg["train_hist_lag"], test_hist_lag)
            keep_nan = no_hist_rows(allx, aux, lag_pf, exclude_first_batch=True)
        for c in cfg["price_fill_cols"]:
            filled = _asof_fill(F[c].values, allx["shop_id"].values, bnum, cfg["price_fill_method"],
                                cate=allx["cate_code"].values)
            if keep_nan is not None:
                filled = np.where(keep_nan, F[c].values, filled)
            F[c] = filled

    if "price" in groups and cfg.get("cold_price_mode", "keep") in ("mask", "mask_new"):
        # ITER-15：新店 = 上架时店铺历史为空（与 shop_hist 组同一个 join、同一套滞后，训练 / 预测两侧一致）。
        lag_cp = np.where(is_tr, cfg["train_hist_lag"], test_hist_lag)
        no_hist = no_hist_rows(allx, aux, lag_cp, exclude_first_batch=cfg["cold_price_mode"] == "mask_new")
        for c in PRICE_NUM_COLS:
            F.loc[no_hist, c] = np.nan

    if "shop_price" in groups:
        sp = _asof_shop_price(allx["shop_id"].values, allx["cate_code"].values, price, bnum)
        for c in sp.columns:
            F[c] = sp[c].values

    if "shop_snapshot" in groups:
        F["score_band"] = allx["score_band"].map(SCORE_BAND_LO).astype(float).values
        F["onsale_band"] = _band_int(allx["onsale_band"]).values
        F["follow_band"] = _band_int(allx["follow_band"]).values
        for c in ["is_old_shop", "is_fashion_shop", "is_quality_shop", "is_mid_price_shop"]:
            F[c] = _flag(allx[c]).values
        F["shop_level"] = allx["shop_level"].map(SHOP_LEVEL).astype(float).values
        F["supplier_layer"] = allx["supplier_layer"].map(SUPPLIER_LAYER).astype(float).values
        reg = aux["shop"].set_index("shop_id")["register_batch"]
        reg_n = batch_num(allx["shop_id"].map(reg).fillna("").values).values
        F["shop_age"] = batch_num(allx["listing_batch"].values).values - reg_n

    if "shop_hist" in groups:
        lag = np.where(is_tr, cfg["train_hist_lag"], test_hist_lag)
        h = join_shop_hist(allx, aux["shop_hist"], lag)
        cum, hit = h["cum_sku"].values.copy(), h["hit_rate"].values.copy()
        gmv = h["gmv_band"].values.copy()
        frac = cfg["cold_mask_frac"]
        if frac > 0:
            rng = np.random.RandomState(seed + 7)
            mask = is_tr & (rng.rand(len(allx)) < frac)
            cum[mask], hit[mask], gmv[mask] = 0.0, np.nan, 0.0
        prior = 0.20  # S+A 全局占比
        F["hist_cum_sku"] = cum
        F["hist_has"] = (cum > 0).astype(float)
        F["hist_hit_rate"] = hit
        F["hist_hit_smooth"] = (np.nan_to_num(hit) * cum + prior * 5.0) / (cum + 5.0)
        F["hist_gmv_band"] = gmv

    if "shop_hist_delta" in groups:
        # ITER-06：店铺历史的动态（本次快照 vs 上一次快照）。两次 join 都走 join_shop_hist，
        # 上一次快照 = 再滞后一批，所以同样不会越过上架批次。
        lag = np.where(is_tr, cfg["train_hist_lag"], test_hist_lag)
        cur = join_shop_hist(allx, aux["shop_hist"], lag)
        prev = join_shop_hist(allx, aux["shop_hist"], lag + 1)
        c_cum, p_cum = cur["cum_sku"].values.copy(), prev["cum_sku"].values.copy()
        c_hit, p_hit = cur["hit_rate"].values.copy(), prev["hit_rate"].values.copy()
        c_gmv, p_gmv = cur["gmv_band"].values.copy(), prev["gmv_band"].values.copy()
        frac = cfg["cold_mask_frac"]
        if frac > 0:  # 与 shop_hist 组用同一个掩码（同 seed、同抽样顺序）
            rng = np.random.RandomState(seed + 7)
            mask = is_tr & (rng.rand(len(allx)) < frac)
            for arr in (c_cum, p_cum, c_gmv, p_gmv):
                arr[mask] = 0.0
            c_hit[mask], p_hit[mask] = np.nan, np.nan
        new_sku = c_cum - p_cum
        F["hd_has_prev"] = (p_cum > 0).astype(float)
        F["hd_hit_prev"] = p_hit
        F["hd_hit_delta"] = c_hit - p_hit
        F["hd_gmv_delta"] = np.where((c_cum > 0) & (p_cum > 0), c_gmv - p_gmv, np.nan)
        F["hd_new_sku"] = new_sku
        F["hd_new_sku_share"] = np.where(c_cum > 0, new_sku / np.maximum(c_cum, 1.0), np.nan)

    if "category_trend" in groups:
        ct = join_cat_trend(allx, aux["cat_trend"])
        for c in ct.columns:
            F["ct_" + c] = ct[c].values

    if "ct_ratio" in groups or "ct_ratio_rel" in groups:
        # ITER-38：类目需求 / 供给比（当期），B01 缺失保留。答疑纪要：supply_count 只做同批同组的相对比较
        cr = join_cat_ratio(allx, aux["cat_trend"])
    if "ct_ratio" in groups:
        F["cr_dem_per_sup"] = cr["dem_per_sup"].values
    if "ct_ratio_rel" in groups:
        F["cr_dps_pct"] = cr["dem_per_sup_pct"].values  # 本批全部类目内的分位
        # 同批、同一评测分组（shop_main_cate）商品之间的相对位置：只用同批商品的无标签特征
        tmp = pd.DataFrame({"b": allx["listing_batch"].values, "g": allx["shop_main_cate"].values,
                            "v": cr["dem_per_sup"].values})
        F["cr_dps_pct_smc"] = tmp.groupby(["b", "g"])["v"].rank(pct=True).values

    if "batch_context" in groups:
        b = allx["listing_batch"].values
        tmp = pd.DataFrame({"b": b, "shop": allx["shop_id"].values, "cate": allx["cate_code"].values})
        F["bc_shop_items"] = tmp.groupby(["b", "shop"])["shop"].transform("size").values
        bsize = tmp.groupby("b")["b"].transform("size").values
        F["bc_cate_share"] = tmp.groupby(["b", "cate"])["cate"].transform("size").values / bsize

    if "batch_shop_profile" in groups:
        # ITER-33：本店本批上新行为（上架当天可见、无标签），新店也有
        natt = to_num(allx["n_attr_types"]).where(lambda v: v >= 0).values
        tmp = pd.DataFrame({"b": allx["listing_batch"].values, "shop": allx["shop_id"].values,
                            "cate": allx["cate_code"].values, "hpr": to_num(allx["has_price_ref"]).values,
                            "natt": natt})
        g = tmp.groupby(["b", "shop"])
        n_items = g["shop"].transform("size").values.astype(float)
        n_cate = g["cate"].transform("nunique").values.astype(float)
        F["bsp_n_cate"] = n_cate
        F["bsp_cate_focus"] = n_items / n_cate
        F["bsp_price_cov"] = g["hpr"].transform("mean").values
        F["bsp_attr_mean"] = g["natt"].transform("mean").values
        F["bsp_same_cate_n"] = tmp.groupby(["b", "shop", "cate"])["shop"].transform("size").values.astype(float)

    if "attr_twin" in groups:
        # ITER-33：本批同款（属性词集合相同）的件数与店铺数，无标签
        akey = allx["attr_vals"].map(_attr_key).values
        tmp = pd.DataFrame({"b": allx["listing_batch"].values, "k": akey, "shop": allx["shop_id"].values})
        g = tmp.groupby(["b", "k"])
        has_k = akey != ""
        F["tw_batch_n"] = np.where(has_k, g["k"].transform("size").values, np.nan)
        F["tw_batch_shops"] = np.where(has_k, g["shop"].transform("nunique").values, np.nan)

    mask_s2s = "shop_knn" in groups and cfg["knn_mode"] == "oof" and cfg["s2s_scope"] == "cold"
    mask_st = "shop_type" in groups and cfg.get("st_scope", "all") == "cold"
    if mask_s2s or mask_st:
        cold_rows = np.concatenate(split_no_hist_rows(train, test, aux, cfg["train_hist_lag"], test_hist_lag))
    if "shop_knn" in groups or "item_knn" in groups:
        windows = list(_neighbor_windows(bnum, n_tr, folds, cfg["knn_mode"], test_hist_lag))
        if "shop_knn" in groups:
            # OOF 参考折未收录某个店铺与该店上架时无历史是两种口径。
            neighbor_cfg = dict(cfg, s2s_scope="all") if mask_s2s else cfg
            neighbors = shop_neighbor_features(allx, bnum, y, windows, neighbor_cfg)
            if mask_s2s:
                neighbors = neighbors.copy()
                neighbors.loc[~cold_rows, :] = np.nan
            F = pd.concat([F, neighbors], axis=1)
        if "item_knn" in groups:
            F = pd.concat([F, item_neighbor_features(allx, y, windows, cfg)], axis=1)

    if "shop_type" in groups:
        keys = shop_type_keys(allx, cfg["st_key"])
        lag = np.where(is_tr, cfg["train_hist_lag"], test_hist_lag)
        variant = cfg["st_variant"]
        if variant in ("lab", "all"):
            eligible = np.ones(n_tr, dtype=bool)
            if cfg["st_lab_scope"] == "new":
                eligible = no_hist_rows(train, aux, lag[:n_tr], exclude_first_batch=False)
            windows = _neighbor_windows(bnum, n_tr, folds, "oof", test_hist_lag)
            lab = shop_type_label_features(keys, allx["shop_id"].values, y, windows, eligible, cfg)
            F = pd.concat([F, lab], axis=1)
        if variant in ("hist", "all"):
            history = join_peer_hist(allx, aux["shop_hist"], keys, lag, cfg["st_min_shops"])
            if cfg["st_hist_mode"] == "cols":
                for name in history:
                    F[name] = history[name].values
            else:
                if "shop_hist" not in groups:
                    raise ValueError("st_hist_mode=fill 要求启用 shop_hist")
                # Use actual available history, not artificial masks used to augment training.
                missing = no_hist_rows(allx, aux, lag, exclude_first_batch=False)
                if mask_st:
                    missing &= cold_rows
                filled = missing & history["st_peer_hit"].notna().values
                F.loc[filled, "hist_hit_rate"] = history.loc[filled, "st_peer_hit"].values
                F.loc[filled, "hist_gmv_band"] = history.loc[filled, "st_peer_gmv"].values
                F["st_filled"] = filled.astype(float)
        if mask_st:
            F.loc[~cold_rows, [name for name in F if name.startswith("st_")]] = np.nan

    Xtr = F[is_tr].reset_index(drop=True)
    Xte = F[~is_tr].reset_index(drop=True)

    if "shop_past_tiers" in groups or "attr_twin" in groups:
        b_tr_n = bnum[is_tr].astype(int)
        b_te_cut = bnum[~is_tr].astype(int) - int(test_hist_lag)
        prior = float(np.mean(GAIN_VEC[y]))

    if "shop_past_tiers" in groups:
        # ITER-33：本店更早批次训练商品的完整档位分布（训练行只看更早批次，测试行看全部训练商品）
        shop = allx["shop_id"].values
        pc = _past_counts(shop[is_tr], b_tr_n, y, shop[~is_tr], b_te_cut)
        for X, (tot, last, nbat) in ((Xtr, pc["tr"]), (Xte, pc["te"])):
            for name, v in _tier_stats(tot, "sp", prior).items():
                X[name] = v
            n_last = last.sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                X["sp_prev_gain"] = np.where(n_last > 0, (last @ GAIN_VEC) / np.maximum(n_last, 1.0), np.nan)
            X["sp_nbatch"] = nbat

    if "attr_twin" in groups:
        # ITER-33：属性词集合完全相同的更早训练商品（同款）；"别家店"= 去掉本店自己的同款
        akey = allx["attr_vals"].map(_attr_key).values
        shop = allx["shop_id"].values
        ks = np.where(akey != "", akey + "|" + shop, "")
        pa = _past_counts(akey[is_tr], b_tr_n, y, akey[~is_tr], b_te_cut)
        ps = _past_counts(ks[is_tr], b_tr_n, y, ks[~is_tr], b_te_cut)
        for X, part in ((Xtr, "tr"), (Xte, "te")):
            tot = pa[part][0]
            other = tot - ps[part][0]
            st = _tier_stats(tot, "tw", prior)
            for name in ("tw_n", "tw_gain", "tw_sa", "tw_cd"):
                X[name] = st[name]
            so = _tier_stats(other, "two", prior)
            X["tw_other_n"] = so["two_n"]
            X["tw_other_gain"] = so["two_gain"]

    if "target_enc" in groups:
        keysets = {
            "cate": allx["cate_code"],
            "smc_cg": allx["shop_main_cate"] + "|" + allx["cate_group"],
            "fm_region": allx["fulfillment_mode"] + "|" + allx["supplier_region"],
            "smc_fm": allx["shop_main_cate"] + "|" + allx["fulfillment_mode"],
        }
        # ITER-15：把"有无站内参照价"拼进键里（价格缺失是结构性的，不同类目里含义不同，F61）
        hpr = allx["has_price_ref"]
        extra = {
            "smc_fm_hpr": allx["shop_main_cate"] + "|" + allx["fulfillment_mode"] + "|" + hpr,
            "cg_fm_hpr": allx["cate_group"] + "|" + allx["fulfillment_mode"] + "|" + hpr,
            "cate_hpr": allx["cate_code"] + "|" + hpr,
        }
        for name in cfg.get("te_extra_keys") or []:
            keysets[name] = extra[name]
        for name, keys in keysets.items():
            k = keys.values
            tr, te = target_encode(k[is_tr], y, k[~is_tr], folds, cfg["te_smoothing"])
            for j, suf in enumerate(["g", "sa", "logn"]):
                Xtr["te_%s_%s" % (name, suf)] = tr[:, j]
                Xte["te_%s_%s" % (name, suf)] = te[:, j]

    if "attr_text" in groups:
        tt = allx["attr_vals"].values
        tcfg = cfg["text"]
        if tcfg.get("by_group"):
            cg = allx["cate_group"].values
            tr, te = text_probs(list(tt[is_tr]), y, list(tt[~is_tr]), folds, cfg,
                                train_group=cg[is_tr], test_group=cg[~is_tr])
        else:
            tr, te = text_probs(list(tt[is_tr]), y, list(tt[~is_tr]), folds, cfg)
        for j, t in enumerate(TIERS):
            Xtr["txt_p_" + t] = tr[:, j]
            Xte["txt_p_" + t] = te[:, j]
        Xtr["txt_egain"] = tr @ GAIN_VEC / 15.0
        Xte["txt_egain"] = te @ GAIN_VEC / 15.0
        if tcfg.get("residual"):
            # ITER-28：文本概率减去类目先验（同一套 OOF 折的 te_cate），只留类目之外的部分
            if "te_cate_g" not in Xtr.columns:
                raise ValueError("text.residual 需要 target_enc 组（te_cate_g / te_cate_sa）")
            for X, P in ((Xtr, tr), (Xte, te)):
                X["txt_res_g"] = P @ GAIN_VEC / 15.0 - X["te_cate_g"].values
                X["txt_res_sa"] = P[:, 0] + P[:, 1] - X["te_cate_sa"].values
        if int(tcfg.get("svd_dims", 0)) > 0:
            str_, ste = text_svd(list(tt[is_tr]), list(tt[~is_tr]), cfg)
            for j in range(str_.shape[1]):
                Xtr["txt_svd_%02d" % j] = str_[:, j]
                Xte["txt_svd_%02d" % j] = ste[:, j]
        if int(tcfg.get("top_values", 0)) > 0:
            vtr, vte, nv = text_top_values(list(tt[is_tr]), list(tt[~is_tr]), int(tcfg["top_values"]))
            for j in range(nv):
                Xtr["txt_v%03d" % j] = vtr[:, j]
                Xte["txt_v%03d" % j] = vte[:, j]

    drop = list(cfg.get("drop_features") or [])
    if drop:
        missing = [c for c in drop if c not in Xtr.columns]
        if missing:
            raise KeyError("drop_features 里的列不存在: %s" % missing)
        Xtr, Xte = Xtr.drop(columns=drop), Xte.drop(columns=drop)
        cat_cols = [c for c in cat_cols if c not in drop]

    return Xtr, y, Xte, cat_cols
