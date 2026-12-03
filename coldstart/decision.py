"""由五档概率得到排序分与放行/驳回决策。

score    = E[gain] / 15，gain = (15, 7, 3, 1, 0)，与分层 NDCG 的增益口径一致；
decision = 放行 当且仅当 E[驳回代价] - E[放行代价] >= margin，
           E[放行] = 2·pB + 3·pC + 4·pD，E[驳回] = 12·pS + 8·pA + 2·pB（代价表 cost_matrix.csv）。
"""
import numpy as np

from .data import COST_ALLOW, COST_REJECT, GAIN, TIERS

GAIN_VEC = np.array([GAIN[t] for t in TIERS], dtype=float)
ALLOW_VEC = np.array([COST_ALLOW[t] for t in TIERS], dtype=float)
REJECT_VEC = np.array([COST_REJECT[t] for t in TIERS], dtype=float)


def scores_from_proba(P):
    return np.clip(P @ GAIN_VEC / 15.0, 0.0, 1.0)


def decision_gap(P):
    """E[驳回代价] - E[放行代价]；> 0 表示放行更划算。"""
    return P @ REJECT_VEC - P @ ALLOW_VEC


def decisions_from_proba(P, margin=0.0):
    return np.where(decision_gap(P) >= margin, "放行", "驳回")


def label_shift_proba(P, source_prior, shrink=1.0, max_iter=100, tol=1e-6):
    """Estimate a target prior from an unlabeled batch and reweight its posteriors."""
    source = np.maximum(np.asarray(source_prior, dtype=float), 1e-12)
    source /= source.sum()

    def reweight(prior):
        adjusted = P * (prior / source)
        return adjusted / adjusted.sum(axis=1, keepdims=True)

    target = source.copy()
    for step in range(1, max_iter + 1):
        updated = reweight(target).mean(axis=0)
        change = np.max(np.abs(updated - target))
        target = updated
        if change < tol:
            break
    if shrink == 0.0:
        adjusted = P
    elif shrink == 1.0:
        adjusted = reweight(target)
    else:
        prior = source ** (1.0 - shrink) * target ** shrink
        adjusted = reweight(prior / prior.sum())
    return adjusted, {"source_prior": source.tolist(), "target_prior": target.tolist(), "iterations": step}


def select_cost_threshold(scores, y, fixed):
    """Find the minimum-cost cutoff on labeled, time-nested predictions."""
    order = np.argsort(scores, kind="stable")
    scores = np.asarray(scores)[order]
    tiers = np.asarray(y)[order]
    delta = REJECT_VEC[tiers] - ALLOW_VEC[tiers]
    costs = np.r_[0.0, np.cumsum(delta)]
    thresholds = np.r_[np.unique(scores), np.nextafter(scores[-1], np.inf), fixed]
    losses = costs[np.searchsorted(scores, thresholds, side="left")]
    best = thresholds[losses == losses.min()]
    return float(best[np.argmin(np.abs(best - fixed))])
