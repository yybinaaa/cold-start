"""训练 + 预测一体化入口（predict.py 与验证脚本共用）。

流程：
  1. fit_bagged：n_bags 个种子各建一次特征、训一次模型，概率取平均（n_bags=1 即单模型）。
  2. 若 calibration != none 或 margin_mode == nested：
     在训练集内部做嵌套时间预测（用 batch <= k-1-gap 训练、预测批次 k），
     得到"像测试集一样"的样本外概率，用它拟合校准器、选阈值。
  3. 排序分默认用原始概率；决策用校准后概率 + 选定阈值。
"""
import copy

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .calibration import apply_calibration, fit_calibration, select_margin
from .data import TIERS, batch_num
from .decision import (decision_gap, decisions_from_proba, label_shift_proba, scores_from_proba,
                       select_cost_threshold)
from .features import PRICE_NUM_COLS, TIER_TO_Y, build_features, no_hist_rows, split_no_hist_rows
from .model import (fit_predict_cost, fit_predict_cumulative, fit_predict_gain, fit_predict_proba,
                    fit_predict_rank, ordinal_proba, resolve_backend)


def _pct(s):
    """全局百分位（并列取平均名次），只保留顺序信息。"""
    return rankdata(s, method="average") / float(len(s))


def _recency_weights(train, cfg):
    """ITER-35：训练行权重 = decay ** (训练集最晚批次 − 本行批次)；decay = 1 时返回 None（不加权）。"""
    d = float(cfg.get("sample_weight_decay", 1.0))
    if d >= 1.0:
        return None
    b = batch_num(train["listing_batch"].values).values.astype(float)
    return np.power(d, np.nanmax(b) - b)


def _fit_uses_cold_rows(cfg):
    return cfg.get("train_rows", "all") == "cold" or bool(cfg.get("cold_finetune", {}).get("rounds", 0))


def _cold_fit_ready(train, aux, cfg):
    if not _fit_uses_cold_rows(cfg):
        return True
    minimum = int(cfg["oof_folds"]) if cfg.get("train_rows") == "cold" else 1
    return no_hist_rows(train, aux, cfg["train_hist_lag"], exclude_first_batch=True).sum() >= minimum


def _rank_feature_cfg(c):
    """ITER-35：LambdaRank 输入用的配置 = 本袋配置 + rank_extra_groups + rank_text_top_values。"""
    cr = copy.deepcopy(c)
    cr["feature_groups"] = list(c["feature_groups"]) + [g for g in c.get("rank_extra_groups", [])
                                                        if g not in c["feature_groups"]]
    if int(c.get("rank_text_top_values", 0)) > 0:
        cr["text"]["top_values"] = int(c["rank_text_top_values"])
    return cr


def fit_bagged(train, test, aux, cfg, test_hist_lag=0, n_bags=None, with_rank=True, n_xgb=None,
               return_parts=False):
    """返回 (P 平均[n,5], 排序模型百分位平均[n] 或 None, backend, 特征列, 排序模型名)。

    n_xgb：额外平均的 XGBoost 五分类个数（ITER-35），默认取 cfg["xgb_bags"]。
    return_parts（ITER-36）：为 True 时第一项只平均 LightGBM 各袋，并在末尾多返回一项"全部袋（含 XGBoost）的平均"；
        两者分别与不混 XGBoost、混 XGBoost 时的 P 逐位相同。
    """
    n_bags = int(cfg["n_bags"] if n_bags is None else n_bags)
    n_xgb = int(cfg.get("xgb_bags", 0) if n_xgb is None else n_xgb)
    cold_weight = cfg.get("cold_sample_weight", 1.0)
    finetune = bool(cfg.get("cold_finetune", {}).get("rounds", 0))
    sep = cfg.get("train_rows", "all") == "cold"
    weight_cold = cold_weight != 1.0 and resolve_backend(cfg["backend"]) == "lightgbm"
    cold_tr = None
    if sep or finetune or weight_cold:
        cold_tr = no_hist_rows(train, aux, cfg["train_hist_lag"], exclude_first_batch=True)
    if sep:
        if cold_tr.sum() < int(cfg["oof_folds"]):
            raise ValueError("train_rows=cold 的新店样本不足以构造 OOF 折")
        train = train.loc[cold_tr].reset_index(drop=True)
        cold_tr = cold_tr[cold_tr]
    if finetune and not cold_tr.any():
        raise ValueError("cold_finetune 需要至少一行新店训练样本")
    w_tr = _recency_weights(train, cfg)
    w_clf = w_tr
    if weight_cold and cold_tr.any():
        weights = np.where(cold_tr, float(cold_weight), 1.0)
        w_clf = weights if w_tr is None else w_tr * weights
    proba_opts = {"cold_rows": cold_tr} if finetune else {}
    rank_own = bool(cfg.get("rank_extra_groups")) or int(cfg.get("rank_text_top_values", 0)) > 0
    use_rank = with_rank and cfg["rank_model"] != "none"
    query = None
    if use_rank:
        if cfg["rank"]["query"] == "batch":
            query = train["listing_batch"].values
        else:
            query = (train["listing_batch"] + "|" + train["shop_main_cate"]).values
    mask_prices = use_rank and cfg.get("rank_cold_price_mode", "keep") == "mask_new"
    mask_extra = use_rank and bool(cfg.get("rank_extra_groups")) and cfg.get("rank_extra_cold_only", False)
    mask_tr = mask_te = None
    if mask_extra:
        mask_tr, mask_te = split_no_hist_rows(train, test, aux, cfg["train_hist_lag"], test_hist_lag)
    elif mask_prices:
        # ITER-15：新店定义与 features.no_hist_rows 一致；最早一批按训练 + 测试合并后的最早批次排除
        both = pd.concat([train[["shop_id", "listing_batch"]], test[["shop_id", "listing_batch"]]],
                         ignore_index=True)
        lag = np.r_[np.full(len(train), cfg["train_hist_lag"], dtype=float),
                    np.full(len(test), test_hist_lag, dtype=float)]
        nh = no_hist_rows(both, aux, lag, exclude_first_batch=True)
        mask_tr, mask_te = nh[:len(train)], nh[len(train):]
    def rank_inputs(c, Xtr, Xte, cat_cols):
        """LambdaRank / XGBoost 排序模型的输入：排序专用特征（ITER-35）+ 新店价格置空（ITER-17）。"""
        Xtr_r, Xte_r, cat_r = Xtr, Xte, cat_cols
        if rank_own:  # ITER-35：排序专用特征；五分类的输入不变
            Xtr_r, _, Xte_r, cat_r = build_features(train, test, aux, _rank_feature_cfg(c),
                                                    test_hist_lag=test_hist_lag)
        if mask_extra:
            added = Xtr_r.columns.difference(Xtr.columns, sort=False)
            if c["rank_text_top_values"] > 0 and "attr_text" in c["feature_groups"]:
                added = added[~added.str.startswith("txt_v")]
            Xtr_r.loc[~mask_tr, added] = np.nan
            Xte_r.loc[~mask_te, added] = np.nan
        pc = [col for col in PRICE_NUM_COLS if col in Xtr_r.columns] if mask_prices else []
        if pc:  # 价格组或价格列被去掉时无需置空（ITER-18 的消融）
            Xtr_r, Xte_r = Xtr_r.copy(), Xte_r.copy()
            Xtr_r.loc[mask_tr, pc] = np.nan
            Xte_r.loc[mask_te, pc] = np.nan
        return Xtr_r, Xte_r, cat_r

    Ps, Rs, backend, cols, rank_used = [], [], None, None, None
    for i in range(n_bags):
        c = copy.deepcopy(cfg)
        c["seed"] = int(cfg["seed"]) + 1000 * i
        Xtr, ytr, Xte, cat_cols = build_features(train, test, aux, c, test_hist_lag=test_hist_lag)
        P, backend, _ = fit_predict_proba(Xtr, ytr, Xte, cat_cols, c, sample_weight=w_clf, **proba_opts)
        Ps.append(P)
        if use_rank:
            Xtr_r, Xte_r, cat_r = rank_inputs(c, Xtr, Xte, cat_cols)
            s, rank_used = fit_predict_rank(Xtr_r, ytr, Xte_r, cat_r, c, query, sample_weight=w_tr)
            Rs.append(_pct(s))
        cols = list(Xtr.columns)
    for j in range(n_xgb):
        # ITER-35：额外的 XGBoost 五分类，种子接在 LightGBM 各袋之后
        c = copy.deepcopy(cfg)
        c["seed"] = int(cfg["seed"]) + 1000 * (n_bags + j)
        Xtr, ytr, Xte, cat_cols = build_features(train, test, aux, c, test_hist_lag=test_hist_lag)
        P, _, _ = fit_predict_proba(Xtr, ytr, Xte, cat_cols, c, sample_weight=w_tr, backend="xgboost")
        Ps.append(P)
    n_xrank = int(cfg.get("xgb_rank_bags", 0)) if use_rank else 0
    for j in range(n_xrank):
        # ITER-37：额外的 XGBoost 排序模型，种子接在五分类各袋之后；百分位与各袋 LambdaRank 一起平均
        c = copy.deepcopy(cfg)
        c["seed"] = int(cfg["seed"]) + 1000 * (n_bags + n_xgb + j)
        Xtr, ytr, Xte, cat_cols = build_features(train, test, aux, c, test_hist_lag=test_hist_lag)
        Xtr_r, Xte_r, cat_r = rank_inputs(c, Xtr, Xte, cat_cols)
        s, _ = fit_predict_rank(Xtr_r, ytr, Xte_r, cat_r, c, query, sample_weight=w_tr, backend="xgboost")
        Rs.append(_pct(s))
    if n_xrank:
        rank_used = "%s+%d×xgboost-rank" % (rank_used, n_xrank)
    R = np.mean(Rs, axis=0) if Rs else None
    if return_parts:
        return np.mean(Ps[:n_bags], axis=0), R, backend, cols, rank_used, np.mean(Ps, axis=0)
    return np.mean(Ps, axis=0), R, backend, cols, rank_used


def _truncate_aux(aux, k):
    out = dict(aux)
    for key in ("shop_hist", "cat_trend"):
        t = aux[key]
        out[key] = t[batch_num(t["batch"].values).values <= k].reset_index(drop=True)
    return out


def _nested_folds(train, aux, cfg):
    cc = cfg["calib"]
    gap, min_tb = int(cc["gap"]), int(cc["min_train_batches"])
    b = batch_num(train["listing_batch"].values).values
    for k in sorted(set(b.tolist())):
        fit_mask = b <= k - 1 - gap
        if len(set(b[fit_mask].tolist())) < min_tb:
            continue
        yield k, train[fit_mask].reset_index(drop=True), train[b == k].reset_index(drop=True), _truncate_aux(aux, k)


def _fit_auxiliary(train, test, aux, cfg, lag, fit, bags=1, seed_offset=0):
    weights = _recency_weights(train, cfg)
    predictions = []
    for i in range(bags):
        bag = dict(cfg, seed=int(cfg["seed"]) + 1000 * (seed_offset + i))
        Xtr, ytr, Xte, cats = build_features(train, test, aux, bag, test_hist_lag=lag)
        predictions.append(fit(Xtr, ytr, Xte, cats, bag, weights))
    return np.mean(predictions, axis=0)


def _blend_probabilities(base, bags, extra, extra_bags):
    return (bags * base + extra_bags * extra) / (bags + extra_bags)


def nested_predictions(train, aux, cfg):
    """训练内时间折预测，供决策校准及阈值选择使用，不训练排序模型。"""
    cc = cfg["calib"]
    gap, bags = int(cc["gap"]), int(cc["n_bags"])
    xgb = int(cfg["xgb_bags"] > 0)
    sub_cfg = dict(cfg, calibration="none", margin_mode="fixed")
    Ps, ys, used, segs = [], [], [], []
    for k, sub_tr, sub_te_full, sub_aux in _nested_folds(train, aux, cfg):
        # 只含观测起点的内折训练窗没有新店样本，无法生成这一模型的嵌套预测。
        if not _cold_fit_ready(sub_tr, sub_aux, sub_cfg):
            continue
        sub_test = sub_te_full.drop(columns=["tier"])
        P, _, _, _, _ = fit_bagged(sub_tr, sub_test, sub_aux, sub_cfg, test_hist_lag=gap,
                                   n_bags=bags, with_rank=False, n_xgb=xgb)
        if cfg["ord_dec"]:
            cumulative = _fit_auxiliary(sub_tr, sub_test, sub_aux, sub_cfg, gap, fit_predict_cumulative,
                                        seed_offset=bags + xgb)
            P = _blend_probabilities(P, bags + xgb, ordinal_proba(cumulative), 1)
        Ps.append(P)
        ys.append(sub_te_full["tier"].map(TIER_TO_Y).values.astype(int))
        segs.append(sub_te_full["fulfillment_mode"].values)
        used.append("B%02d" % int(k))
    if not Ps:
        return None, None, [], None
    return np.vstack(Ps), np.concatenate(ys), used, np.concatenate(segs)


def _nested_cold(train, aux, used, gap):
    """嵌套预测各行是否为新店（与 nested_predictions 的行顺序一致：按 used 的批次依次拼接）。

    新店定义同 features.no_hist_rows，滞后取嵌套的 gap（与嵌套预测时的 test_hist_lag 相同）。
    """
    b = batch_num(train["listing_batch"].values).values
    out = []
    for u in used:
        sub = train[b == int(u[1:])].reset_index(drop=True)
        out.append(no_hist_rows(sub, aux, np.full(len(sub), gap, dtype=float), exclude_first_batch=False))
    return np.concatenate(out) if out else np.zeros(0, dtype=bool)


def _segments(fulfillment):
    """calib_by=fulfillment 的分组：全托管 vs 非全托管（半托管与自运营样本少、分布相近，合并）。"""
    return np.where(np.asarray(fulfillment) == "全托管", "full", "other")


def calibrate_by_segment(P, seg, Pn, yn, segn, cfg, groups=None):
    """分组拟合校准器并分别作用到 P（测试）与 Pn（嵌套样本，供选阈值）。返回 (P', Pn', params)。"""
    mode = cfg["calibration"]
    glob = fit_calibration(Pn, yn, mode)
    params = {"global": glob}
    P_out, Pn_out = apply_calibration(P, glob), apply_calibration(Pn, glob)
    if groups is None and cfg["calib_by"] == "none":
        return P_out, Pn_out, glob
    for name in (("full", "other") if groups is None else groups):
        mn = segn == name
        if mn.sum() < int(cfg["calib_min_rows"]):
            params[name] = "global"
            continue
        p = fit_calibration(Pn[mn], yn[mn], mode)
        params[name] = p
        mt = seg == name
        P_out[mt] = apply_calibration(P[mt], p)
        Pn_out[mn] = apply_calibration(Pn[mn], p)
    return P_out, Pn_out, params


def _calibrate_split(P, Pn, yn, segn, used, train, test, aux, cfg, lag, cold_te=None):
    seg, segn = _segments(test["fulfillment_mode"].values), _segments(segn)
    segment_by = cfg["calib"].get("segment_by", "fulfillment")
    if segment_by == "fulfillment":
        return calibrate_by_segment(P, seg, Pn, yn, segn, cfg)
    if cold_te is None:
        cold_te = no_hist_rows(test, aux, lag, exclude_first_batch=False)
    cold_n = _nested_cold(train, aux, used, int(cfg["calib"]["gap"]))
    groups = ("cold", "warm")
    types = np.where(cold_te, "cold", "warm")
    types_n = np.where(cold_n, "cold", "warm")
    if segment_by == "cold_fulfillment":
        groups = tuple(s + "_" + f for s in groups for f in ("full", "other"))
        types = np.char.add(np.char.add(types, "_"), seg)
        types_n = np.char.add(np.char.add(types_n, "_"), segn)
    return calibrate_by_segment(P, types, Pn, yn, types_n, cfg, groups)


def _shift_decision_proba(P, train, test, aux, cfg, nested, cold_te):
    ls = cfg["label_shift"]
    source = ls["source_prior"]
    priors = {}
    if source == "nested" and nested is not None:
        Pn, _, used = nested
        priors["global"] = Pn.mean(axis=0)
        if ls["mode"] == "segment":
            cold = _nested_cold(train, aux, used, int(cfg["calib"]["gap"]))
            for segment, mask in (("cold", cold), ("warm", ~cold)):
                if mask.any():
                    priors[segment] = Pn[mask].mean(axis=0)
    else:
        source = "train_fallback" if source == "nested" else "train"
        y = train["tier"].map(TIER_TO_Y).values
        priors["global"] = np.bincount(y, minlength=len(TIERS)) / len(y)

    P_out = P.copy()
    batches = test["listing_batch"].values
    segments = np.where(cold_te, "cold", "warm") if ls["mode"] == "segment" else np.full(len(test), "global")
    report = {}
    for batch in np.unique(batches):
        in_batch = batches == batch
        report[batch] = {}
        for segment in np.unique(segments[in_batch]):
            rows = in_batch & (segments == segment)
            prior = priors.get(segment, priors["global"])
            P_out[rows], result = label_shift_proba(P[rows], prior, ls["shrink"], ls["max_iter"], ls["tol"])
            report[batch][segment] = dict(result, n=int(rows.sum()), source=source,
                                          global_fallback=segment != "global" and segment not in priors)
    return P_out, report


def _direct_decision(train, test, aux, cfg, lag, selected):
    cs = cfg["cs_decision"]
    fixed = 0.5 if cs["mode"] == "binary" else 0.0
    cutoff = fixed
    values = _fit_auxiliary(train, test, aux, cfg, lag, fit_predict_cost, bags=cs["bags"])
    used = []
    if cs["threshold"] == "nested":
        scores, labels = [], []
        for k, sub_tr, sub_full, sub_aux in _nested_folds(train, aux, cfg):
            sub_test = sub_full.drop(columns=["tier"])
            scores.append(_fit_auxiliary(sub_tr, sub_test, sub_aux, cfg, int(cfg["calib"]["gap"]),
                                         fit_predict_cost, bags=cs["bags"]))
            labels.append(sub_full["tier"].map(TIER_TO_Y).values)
            used.append("B%02d" % int(k))
        if scores:
            cutoff = select_cost_threshold(np.concatenate(scores), np.concatenate(labels), fixed)
    decisions = np.where(values[selected] >= cutoff, "放行", "驳回")
    return decisions, {"margin": cutoff, "fixed_margin": fixed, "nested_batches": used,
                       "n_applied": int(selected.sum())}


def run(train, test, aux, cfg, test_hist_lag=0):
    """返回 (pred_df, info)。pred_df 列：item_id, score, decision, p_S..p_D（决策用概率）, gap。"""
    # ITER-36：xgb_score_only 时 XGBoost 只进排序分；决策链路一律用不混 XGBoost 的配置 cfg_dec
    xgb_score = bool(cfg.get("xgb_score_only")) and int(cfg.get("xgb_bags", 0)) > 0
    cfg_dec, P_mix = cfg, None
    if xgb_score:
        cfg_dec = copy.deepcopy(cfg)
        cfg_dec["xgb_bags"] = 0
        P, R, backend, cols, rank_used, P_mix = fit_bagged(train, test, aux, cfg, test_hist_lag=test_hist_lag,
                                                           return_parts=True)
    else:
        P, R, backend, cols, rank_used = fit_bagged(train, test, aux, cfg, test_hist_lag=test_hist_lag)
    info = {"backend": backend, "n_features": len(cols), "features": cols, "rank_model": rank_used,
            "calibration": None, "margin": float(cfg["decision_margin"]), "nested_batches": []}

    ls, cs = cfg["label_shift"], cfg["cs_decision"]
    cold_score_overrides = cfg.get("cold_score_overrides")
    ord_score = None
    if cfg["ord_bags"]:
        rank_bags = int(cfg["n_bags"]) + cfg["xgb_bags"]
        cumulative = _fit_auxiliary(train, test, aux, cfg, test_hist_lag, fit_predict_cumulative,
                                    bags=cfg["ord_bags"], seed_offset=rank_bags + cfg["xgb_rank_bags"])
        ordered = ordinal_proba(cumulative)
        ord_score = _blend_probabilities(P_mix if xgb_score else P, rank_bags, ordered, cfg["ord_bags"])
        if cfg["ord_dec"]:
            P = _blend_probabilities(P, int(cfg["n_bags"]) + cfg_dec["xgb_bags"], ordered, cfg["ord_bags"])

    P_dec, P_for_score, margin = P, P, float(cfg["decision_margin"])
    nested = None
    cold_te = None
    if (cfg.get("rank_weight_cold") is not None or cfg.get("cold_decision_margin") is not None
            or cold_score_overrides
            or cfg["calib"].get("segment_by", "fulfillment") != "fulfillment"
            or ls["mode"] == "segment" or (cs["mode"] != "none" and cs["scope"] == "cold")):
        # ITER-25：新店 = 上架时店铺无历史（测试集只有一个批次，不排除"最早一批"）
        cold_te = no_hist_rows(test, aux, np.full(len(test), test_hist_lag, dtype=float), exclude_first_batch=False)
        info["n_cold"] = int(cold_te.sum())
    if (cfg["calibration"] != "none" or cfg["margin_mode"] == "nested" or cfg.get("cold_decision_margin") == "nested"
            or (ls["mode"] != "none" and ls["source_prior"] == "nested")):
        Pn, yn, used, segn = nested_predictions(train, aux, cfg_dec)
        info["nested_batches"] = used
        if Pn is not None:
            if cfg["calibration"] != "none":
                raw_nested = Pn
                P_dec, Pn, params = _calibrate_split(
                    P, Pn, yn, segn, used, train, test, aux, cfg, test_hist_lag, cold_te)
                info["calibration"] = params
                if cfg["calib"]["apply_to_score"]:
                    P_for_score = P_dec
                    if cfg["calib"].get("segment_by", "fulfillment") != "fulfillment":
                        P_for_score, _, _ = calibrate_by_segment(
                            P, _segments(test["fulfillment_mode"].values), raw_nested, yn, _segments(segn), cfg)
            if cfg["margin_mode"] == "nested":
                cc = cfg["calib"]
                margin, mstat = select_margin(Pn, yn, cc["margin_lo"], cc["margin_hi"], cc["margin_step"])
                info["margin_stats"] = mstat
            info["margin"] = margin
            info["n_nested"] = int(len(yn))
            nested = (Pn, yn, used)

    P_score = P_mix if xgb_score else P_for_score
    if ord_score is not None:
        P_score = ord_score
    margins = np.full(len(test), margin)
    cdm = cfg.get("cold_decision_margin")
    if cdm is not None:
        # ITER-25：新店商品单独的放行阈值；老店决策不变
        m_cold = margin
        if cdm == "nested":
            if nested is not None:
                Pn_c, yn_c, used_c = nested
                cold_n = _nested_cold(train, aux, used_c, int(cfg["calib"]["gap"]))
                if cold_n.sum() >= int(cfg["calib_min_rows"]):
                    cc = cfg["calib"]
                    m_cold, mstat_c = select_margin(Pn_c[cold_n], yn_c[cold_n],
                                                    cc["margin_lo"], cc["margin_hi"], cc["margin_step"])
                    info["cold_margin_stats"] = dict(mstat_c, n_nested_cold=int(cold_n.sum()))
                else:
                    info["cold_margin_stats"] = {"fallback": "global", "n_nested_cold": int(cold_n.sum())}
        else:
            m_cold = float(cdm)
        info["cold_margin"] = float(m_cold)
        margins[cold_te] = m_cold
    if cfg.get("cold_decision_overrides"):
        # ITER-35：新店商品（上架时店铺无历史）的决策改用另一套配置的五分类模型（自带嵌套校准）；
        # 排序分与老店决策不变。新店定义同 no_hist_rows（测试集只有一个批次，不排除"最早一批"）。
        cfg_c = copy.deepcopy(cfg_dec)
        cfg_c["cold_sample_weight"] = 1.0
        cfg_c.update(copy.deepcopy(cfg["cold_decision_overrides"]))
        cfg_c["cold_decision_overrides"], cfg_c["warm_decision_overrides"] = {}, {}
        cold = (cold_te if cold_te is not None else
                no_hist_rows(test, aux, np.full(len(test), test_hist_lag, dtype=float), exclude_first_batch=False))
        if _cold_fit_ready(train, aux, cfg_c):
            P_c, margin_c, info_c = _decision_proba(train, test, aux, cfg_c, test_hist_lag)
            margins[cold] = margin_c
            P_dec = np.where(cold[:, None], P_c, P_dec)
            info["cold_decision"] = {"n_cold": int(cold.sum()), "overrides": cfg["cold_decision_overrides"],
                                     "calibration": info_c.get("calibration"), "margin": margin_c}
            if _fit_uses_cold_rows(cfg_c):
                info["cold_decision"]["nested_batches"] = info_c.get("nested_batches", [])
    warm_applied = np.zeros(len(test), dtype=bool)
    if cfg.get("warm_decision_overrides"):
        # ITER-21：老店商品的决策改用另一套配置的五分类模型（自带嵌套校准）；排序分不变，新店决策不变。
        # ITER-32：只对批次间隔 >= warm_decision_min_gap 的商品启用；没有这样的商品时不训练老店模型。
        gap_rows = batch_gap(train, test)
        min_gap = int(cfg.get("warm_decision_min_gap", 0))
        on = gap_rows >= min_gap
        info["warm_decision"] = {"min_gap": min_gap, "max_gap": int(np.nanmax(gap_rows)),
                                 "applied": bool(on.any()), "overrides": cfg["warm_decision_overrides"],
                                 "n_warm": None, "n_applied": 0, "calibration": None, "margin": None}
        if on.any():
            cfg_w = copy.deepcopy(cfg_dec)
            cfg_w.update(cold_sample_weight=1.0, train_rows="all", cold_finetune={"rounds": 0})
            cfg_w["calib"]["segment_by"] = "fulfillment"
            cfg_w.update(copy.deepcopy(cfg["warm_decision_overrides"]))
            cfg_w["warm_decision_overrides"] = {}
            P_w, margin_w, info_w = _decision_proba(train, test, aux, cfg_w, test_hist_lag)
            # 测试集只有一个批次，不能排除"最早一批"（否则全部被排除）
            warm = ~no_hist_rows(test, aux, np.full(len(test), test_hist_lag, dtype=float),
                                 exclude_first_batch=False)
            warm_applied = warm & on
            margins[warm_applied] = margin_w
            P_dec = np.where(warm_applied[:, None], P_w, P_dec)
            info["warm_decision"].update({"n_warm": int(warm.sum()), "n_applied": int(warm_applied.sum()),
                                          "calibration": info_w.get("calibration"), "margin": margin_w})

    if ls["mode"] != "none":
        P_dec, info["label_shift"] = _shift_decision_proba(P_dec, train, test, aux, cfg, nested, cold_te)
        if ls["apply_to_score"]:
            P_score = P_dec
    dec = decisions_from_proba(P_dec, margins)
    if cs["mode"] != "none":
        selected = cold_te & ~warm_applied if cs["scope"] == "cold" else ~warm_applied
        if selected.any():
            dec[selected], info["cs_decision"] = _direct_decision(train, test, aux, cfg, test_hist_lag, selected)

    score = scores_from_proba(P_score)
    cold_gain = None
    if cold_score_overrides and cold_te.any():
        cfg_score = dict(cfg, cold_sample_weight=1.0)
        cfg_score.update(cold_score_overrides)
        if _cold_fit_ready(train, aux, cfg_score):
            P_cold_score, _, _, _, _ = fit_bagged(train, test, aux, cfg_score, test_hist_lag=test_hist_lag,
                                                  with_rank=False)
            cold_gain = scores_from_proba(P_cold_score[cold_te])
    if R is not None:
        # 排序模型和期望增益按全体测试商品的百分位混合。
        w = float(cfg["rank_weight"])
        if cfg.get("rank_weight_cold") is not None:
            w = np.where(cold_te, float(cfg["rank_weight_cold"]), w)
        gain_pct = _pct(score)
        if cold_gain is not None:
            # 全批期望增益的百分位会随新店变化。只取重新计算后的新店行，保留老店原百分位。
            mixed_gain = score.copy()
            mixed_gain[cold_te] = cold_gain
            gain_pct[cold_te] = _pct(mixed_gain)[cold_te]
        score = w * R + (1.0 - w) * gain_pct
    elif cold_gain is not None:
        score[cold_te] = cold_gain
    if cfg["reg_score_weight"] > 0.0:
        w_reg = cfg["reg_score_weight"]
        gain = _fit_auxiliary(train, test, aux, cfg, test_hist_lag, fit_predict_gain)
        score = (1.0 - w_reg) * score + w_reg * _pct(gain)
    pred = pd.DataFrame({"item_id": test["item_id"].values, "score": np.round(score, 6)})
    pred["decision"] = dec
    for j, t in enumerate(TIERS):
        pred["p_" + t] = P_dec[:, j]
    pred["gap"] = decision_gap(P_dec)
    return pred, info


def batch_gap(train, test):
    """每件测试商品的上架批次 − 训练集最晚批次（ITER-32）。

    终评公开集 B06 为 1、隐藏集 B07 为 2；验证的 public / hidden 场景同样是 1 / 2（训练集截止到 v−1 / v−2）。
    只用两张表的 listing_batch，不涉及标签。
    """
    last = np.nanmax(batch_num(train["listing_batch"].values).values)
    return batch_num(test["listing_batch"].values).values.astype(float) - float(last)


def _decision_proba(train, test, aux, cfg, test_hist_lag):
    """只走决策链路：五分类（不训练排序模型）+ 嵌套校准 + margin。返回 (校准后概率, margin, info)。"""
    P, _, _, _, _ = fit_bagged(train, test, aux, cfg, test_hist_lag=test_hist_lag, with_rank=False)
    if cfg["ord_dec"]:
        bags = int(cfg["n_bags"]) + cfg["xgb_bags"]
        cumulative = _fit_auxiliary(train, test, aux, cfg, test_hist_lag, fit_predict_cumulative,
                                    bags=cfg["ord_bags"], seed_offset=bags)
        P = _blend_probabilities(P, bags, ordinal_proba(cumulative), cfg["ord_bags"])
    info = {}
    P_dec, margin = P, float(cfg["decision_margin"])
    if cfg["calibration"] != "none" or cfg["margin_mode"] == "nested":
        Pn, yn, used, segn = nested_predictions(train, aux, cfg)
        info["nested_batches"] = used
        if Pn is not None:
            if cfg["calibration"] != "none":
                P_dec, Pn, params = _calibrate_split(
                    P, Pn, yn, segn, used, train, test, aux, cfg, test_hist_lag)
                info["calibration"] = params
            if cfg["margin_mode"] == "nested":
                cc = cfg["calib"]
                margin, _ = select_margin(Pn, yn, cc["margin_lo"], cc["margin_hi"], cc["margin_step"])
    return P_dec, margin, info


def write_submission(pred, path):
    """严格三列、UTF-8、固定格式（保证逐字节确定性）。"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("item_id,score,decision\n")
        for i, s, d in zip(pred["item_id"].values, pred["score"].values, pred["decision"].values):
            f.write("%s,%.6f,%s\n" % (i, float(s), d))
