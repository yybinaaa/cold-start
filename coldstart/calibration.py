"""决策概率的校准与阈值选择（只用训练标签，按时间嵌套构造校准样本）。

动机（ITER-00 诊断 / ITER-01 F8）：模型系统性低估 S+A，各批次 S+A 基础占比在漂移
（B02–B03 约 18%，B05 22.3%），默认阈值 0 偏保守。在验证批上直接扫阈值会过拟合，
所以校准器和阈值都在"训练集内部、用过去预测未来"的嵌套预测上拟合。

校准形式：p' = softmax(log p / T + b)，b_D 固定为 0。
  bias   : T = 1，只学 4 个偏置（先验漂移校正）
  vector : 同时学 T 和 4 个偏置
"""
import numpy as np
from scipy.optimize import minimize

from .decision import ALLOW_VEC, REJECT_VEC


def apply_calibration(P, params):
    if params is None:
        return P
    T, b = params["T"], np.asarray(params["b"], dtype=float)
    z = np.log(np.clip(P, 1e-9, 1.0)) / T + b
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_calibration(P, y, mode, l2=1e-3):
    """最小化 NLL（加很小的 L2 防止偏置发散）。返回 {"T", "b", "nll_before", "nll_after"}。"""
    logP = np.log(np.clip(P, 1e-9, 1.0))
    n, k = P.shape
    idx = np.arange(n)

    def unpack(x):
        if mode == "vector":
            return float(np.exp(x[0])), np.append(x[1:], 0.0)
        return 1.0, np.append(x, 0.0)

    def nll(x):
        T, b = unpack(x)
        z = logP / T + b
        z = z - z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=1))
        return float((lse - z[idx, y]).mean() + l2 * np.sum(b ** 2))

    x0 = np.zeros(k if mode == "vector" else k - 1)
    res = minimize(nll, x0, method="L-BFGS-B")
    T, b = unpack(res.x)
    return {"T": T, "b": [float(v) for v in b], "nll_before": nll(np.zeros_like(x0)),
            "nll_after": float(res.fun)}


def decision_cost(P, y, margin):
    gap = P @ REJECT_VEC - P @ ALLOW_VEC
    allow = gap >= margin
    return float(np.where(allow, ALLOW_VEC[y], REJECT_VEC[y]).mean())


def select_margin(P, y, lo, hi, step):
    """在网格上找实际代价最小的阈值；并列时取最接近 0 的（更保守地偏离默认）。"""
    grid = np.round(np.arange(lo, hi + 1e-9, step), 6)
    costs = np.array([decision_cost(P, y, m) for m in grid])
    best = costs.min()
    cands = grid[np.isclose(costs, best, rtol=0, atol=1e-12)]
    m = float(cands[np.argmin(np.abs(cands))])
    return m, {"cost_at_0": decision_cost(P, y, 0.0), "cost_best": float(best)}
