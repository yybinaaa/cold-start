"""训练 + 预测一体化入口（predict.py 与验证脚本共用）。"""
import numpy as np
import pandas as pd

from .decision import decision_gap, decisions_from_proba, scores_from_proba
from .features import build_features
from .model import fit_predict_proba
from .data import TIERS


def run(train, test, aux, cfg, test_hist_lag=0):
    """返回 (pred_df, info)。pred_df 列：item_id, score, decision, p_S..p_D, gap。"""
    Xtr, ytr, Xte, cat_cols = build_features(train, test, aux, cfg, test_hist_lag=test_hist_lag)
    P, backend, model = fit_predict_proba(Xtr, ytr, Xte, cat_cols, cfg)
    pred = pd.DataFrame({"item_id": test["item_id"].values})
    pred["score"] = np.round(scores_from_proba(P), 6)
    pred["decision"] = decisions_from_proba(P, cfg["decision_margin"])
    for j, t in enumerate(TIERS):
        pred["p_" + t] = P[:, j]
    pred["gap"] = decision_gap(P)
    info = {"backend": backend, "n_features": Xtr.shape[1], "features": list(Xtr.columns),
            "model": model}
    return pred, info


def write_submission(pred, path):
    """严格三列、UTF-8、固定格式（保证逐字节确定性）。"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("item_id,score,decision\n")
        for i, s, d in zip(pred["item_id"].values, pred["score"].values, pred["decision"].values):
            f.write("%s,%.6f,%s\n" % (i, float(s), d))
