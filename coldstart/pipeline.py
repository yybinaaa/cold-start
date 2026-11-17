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

from .calibration import apply_calibration, fit_calibration, select_margin
from .data import TIERS, batch_num
from .decision import decision_gap, decisions_from_proba, scores_from_proba
from .features import TIER_TO_Y, build_features
from .model import fit_predict_proba


def fit_bagged(train, test, aux, cfg, test_hist_lag=0, n_bags=None):
    n_bags = int(cfg["n_bags"] if n_bags is None else n_bags)
    Ps, backend, cols = [], None, None
    for i in range(n_bags):
        c = copy.deepcopy(cfg)
        c["seed"] = int(cfg["seed"]) + 1000 * i
        Xtr, ytr, Xte, cat_cols = build_features(train, test, aux, c, test_hist_lag=test_hist_lag)
        P, backend, _ = fit_predict_proba(Xtr, ytr, Xte, cat_cols, c)
        Ps.append(P)
        cols = list(Xtr.columns)
    return np.mean(Ps, axis=0), backend, cols


def _truncate_aux(aux, k):
    out = dict(aux)
    for key in ("shop_hist", "cat_trend"):
        t = aux[key]
        out[key] = t[batch_num(t["batch"].values).values <= k].reset_index(drop=True)
    return out


def nested_predictions(train, aux, cfg):
    """训练集内部的嵌套时间预测。返回 (P[n,5], y[n], 用到的批次列表)；没有可用折时返回 (None, None, [])。"""
    cc = cfg["calib"]
    gap, min_tb = int(cc["gap"]), int(cc["min_train_batches"])
    b = batch_num(train["listing_batch"].values).values
    sub_cfg = copy.deepcopy(cfg)
    sub_cfg["calibration"], sub_cfg["margin_mode"] = "none", "fixed"
    Ps, ys, used = [], [], []
    for k in sorted(set(b.tolist())):
        fit_mask = b <= k - 1 - gap
        if len(set(b[fit_mask].tolist())) < min_tb:
            continue
        sub_tr = train[fit_mask].reset_index(drop=True)
        sub_te_full = train[b == k].reset_index(drop=True)
        P, _, _ = fit_bagged(sub_tr, sub_te_full.drop(columns=["tier"]), _truncate_aux(aux, k), sub_cfg,
                             test_hist_lag=gap, n_bags=cc["n_bags"])
        Ps.append(P)
        ys.append(sub_te_full["tier"].map(TIER_TO_Y).values.astype(int))
        used.append("B%02d" % int(k))
    if not Ps:
        return None, None, []
    return np.vstack(Ps), np.concatenate(ys), used


def run(train, test, aux, cfg, test_hist_lag=0):
    """返回 (pred_df, info)。pred_df 列：item_id, score, decision, p_S..p_D（决策用概率）, gap。"""
    P, backend, cols = fit_bagged(train, test, aux, cfg, test_hist_lag=test_hist_lag)
    info = {"backend": backend, "n_features": len(cols), "features": cols,
            "calibration": None, "margin": float(cfg["decision_margin"]), "nested_batches": []}

    P_dec, margin = P, float(cfg["decision_margin"])
    if cfg["calibration"] != "none" or cfg["margin_mode"] == "nested":
        Pn, yn, used = nested_predictions(train, aux, cfg)
        info["nested_batches"] = used
        if Pn is not None:
            params = None
            if cfg["calibration"] != "none":
                params = fit_calibration(Pn, yn, cfg["calibration"])
                P_dec = apply_calibration(P, params)
                Pn = apply_calibration(Pn, params)
                info["calibration"] = params
            if cfg["margin_mode"] == "nested":
                cc = cfg["calib"]
                margin, mstat = select_margin(Pn, yn, cc["margin_lo"], cc["margin_hi"], cc["margin_step"])
                info["margin_stats"] = mstat
            info["margin"] = margin
            info["n_nested"] = int(len(yn))

    P_score = P_dec if cfg["calib"]["apply_to_score"] else P
    pred = pd.DataFrame({"item_id": test["item_id"].values})
    pred["score"] = np.round(scores_from_proba(P_score), 6)
    pred["decision"] = decisions_from_proba(P_dec, margin)
    for j, t in enumerate(TIERS):
        pred["p_" + t] = P_dec[:, j]
    pred["gap"] = decision_gap(P_dec)
    return pred, info


def write_submission(pred, path):
    """严格三列、UTF-8、固定格式（保证逐字节确定性）。"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("item_id,score,decision\n")
        for i, s, d in zip(pred["item_id"].values, pred["score"].values, pred["decision"].values):
            f.write("%s,%.6f,%s\n" % (i, float(s), d))
