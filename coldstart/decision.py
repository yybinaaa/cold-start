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
