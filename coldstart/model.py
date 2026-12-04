"""五分类 GBDT 后端。lightgbm（官方环境有）优先，sklearn HistGradientBoosting 兜底。

两个后端结果不会逐位相同：迭代日志里每条结果都要写明 backend。
确定性：固定 seed、单线程、lightgbm deterministic=True + force_row_wise=True。
"""
import numpy as np

from .data import TIERS
from .decision import ALLOW_VEC, GAIN_VEC, REJECT_VEC


def resolve_backend(name):
    if name == "xgboost":  # ITER-35：只用于 xgb_bags 的额外五分类，不能作为主后端
        import xgboost  # noqa: F401
        return "xgboost"
    if name in ("auto", "lightgbm"):
        try:
            import lightgbm  # noqa: F401
            return "lightgbm"
        except ImportError:
            if name == "lightgbm":
                raise
    return "sklearn"


def _lgbm_classifier_params(cfg):
    g = cfg["gbdt"]
    return dict(n_estimators=g["n_estimators"], learning_rate=g["learning_rate"],
                num_leaves=g["num_leaves"], min_child_samples=g["min_child_samples"],
                subsample=g["subsample"], subsample_freq=1, colsample_bytree=g["colsample_bytree"],
                reg_lambda=g["reg_lambda"], random_state=cfg["seed"], n_jobs=cfg["n_threads"],
                deterministic=True, force_row_wise=True, verbose=-1)


def _finetuned_classifier(Xtr, ytr, cat_cols, cfg, sample_weight, cold_rows):
    """先训练基座，再在共享的特征空间上只用新店行续训。"""
    import lightgbm as lgb

    ft = cfg["cold_finetune"]
    params = _lgbm_classifier_params(cfg)
    rounds = params.pop("n_estimators")
    params["num_threads"] = params.pop("n_jobs")
    params.update(objective="multiclass", num_class=len(TIERS))

    def dataset(rows):
        weights = None if sample_weight is None else sample_weight[rows]
        return lgb.Dataset(Xtr.iloc[rows], label=ytr[rows], weight=weights, categorical_feature=cat_cols)

    base_rows = ~cold_rows if ft.get("base", "all") == "warm" else slice(None)
    base = lgb.train(params, dataset(base_rows), num_boost_round=rounds)
    params["learning_rate"] *= ft.get("lr_scale", 0.5)
    return lgb.train(params, dataset(cold_rows), num_boost_round=ft["rounds"], init_model=base)


def fit_predict_proba(Xtr, ytr, Xte, cat_cols, cfg, sample_weight=None, backend=None, cold_rows=None):
    """返回 (P_test[n,5], backend_name, model)。

    sample_weight：训练行权重（ITER-35 sample_weight_decay），None = 不加权（与原行为逐位相同）。
    backend：覆盖 cfg["backend"]，只用于 ITER-35 的 xgb_bags（"xgboost"）。
    """
    backend = resolve_backend(backend or cfg["backend"])
    g = cfg["gbdt"]
    seed = cfg["seed"]
    # 训练集里全缺失的列没有信息（例如训练只覆盖 B01–B02 时的 ct_demand_prev），统一剔除
    keep = [c for c in Xtr.columns if Xtr[c].notna().any()]
    Xtr, Xte = Xtr[keep], Xte[keep]
    cols = list(Xtr.columns)
    if cold_rows is not None:
        if backend != "lightgbm":
            raise ValueError("cold_finetune 需要 LightGBM 后端")
        cats = [c for c in cat_cols if c in cols]
        model = _finetuned_classifier(Xtr, ytr, cats, cfg, sample_weight, cold_rows)
        return model.predict(Xte, num_threads=cfg["n_threads"]), backend, model
    if backend == "lightgbm":
        import lightgbm as lgb
        model = lgb.LGBMClassifier(objective="multiclass", **_lgbm_classifier_params(cfg))
        model.fit(Xtr, ytr, sample_weight=sample_weight, categorical_feature=[c for c in cat_cols if c in cols])
        P = model.predict_proba(Xte)
        classes = model.classes_
    elif backend == "xgboost":
        import xgboost as xgb
        classes = np.unique(ytr)          # XGBoost 要求类别连续编号；缺档时映射回 5 档
        model = xgb.XGBClassifier(
            objective="multi:softprob",
            n_estimators=g["n_estimators"],
            learning_rate=g["learning_rate"],
            max_depth=0, max_leaves=g["num_leaves"], grow_policy="lossguide", tree_method="hist",
            subsample=g["subsample"],
            colsample_bytree=g["colsample_bytree"],
            reg_lambda=g["reg_lambda"],
            random_state=seed,
            n_jobs=cfg["n_threads"],
            verbosity=0,
        )
        model.fit(Xtr.values.astype(float), np.searchsorted(classes, ytr), sample_weight=sample_weight)
        P = model.predict_proba(Xte.values.astype(float))
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier
        mask = np.array([c in cat_cols for c in cols])
        model = HistGradientBoostingClassifier(
            max_iter=g["n_estimators"],
            learning_rate=g["learning_rate"],
            max_leaf_nodes=g["num_leaves"],
            min_samples_leaf=g["min_child_samples"],
            l2_regularization=g["reg_lambda"],
            max_features=g["colsample_bytree"],
            categorical_features=mask if mask.any() else None,
            early_stopping=False,
            random_state=seed,
        )
        model.fit(Xtr.values, ytr, sample_weight=sample_weight)
        P = model.predict_proba(Xte.values)
        classes = model.classes_
    full = np.zeros((len(Xte), len(TIERS)))
    full[:, classes] = P
    return full, backend, model


def _predict_lgbm_target(Xtr, y, Xte, cats, cfg, weights, binary=False):
    import lightgbm as lgb

    keep = Xtr.columns[Xtr.notna().any()]
    if binary and np.unique(y).size == 1:
        return np.full(len(Xte), float(y[0]))
    params = _lgbm_classifier_params(cfg)
    model = lgb.LGBMClassifier(objective="binary", **params) if binary else lgb.LGBMRegressor(
        objective="regression", **params)
    model.fit(Xtr[keep], y, sample_weight=weights, categorical_feature=[c for c in cats if c in keep])
    return model.predict_proba(Xte[keep])[:, 1] if binary else model.predict(Xte[keep])


def fit_predict_cumulative(Xtr, y, Xte, cats, cfg, weights):
    """Predict the four exceedance probabilities in order S, ≥A, ≥B, ≥C."""
    return np.column_stack([_predict_lgbm_target(Xtr, y <= threshold, Xte, cats, cfg, weights, binary=True)
                            for threshold in range(len(TIERS) - 1)])


def ordinal_proba(cumulative):
    """Project averaged exceedances to monotone order and recover the five tiers."""
    adjusted = np.maximum.accumulate(cumulative, axis=1)
    proba = np.clip(np.diff(adjusted, axis=1, prepend=0.0, append=1.0), 0.0, 1.0)
    return proba / proba.sum(axis=1, keepdims=True)


def fit_predict_gain(Xtr, y, Xte, cats, cfg, weights):
    return _predict_lgbm_target(Xtr, GAIN_VEC[y], Xte, cats, cfg, weights)


def fit_predict_cost(Xtr, y, Xte, cats, cfg, weights):
    delta = REJECT_VEC[y] - ALLOW_VEC[y]
    if cfg["cs_decision"]["mode"] == "reg":
        return _predict_lgbm_target(Xtr, delta, Xte, cats, cfg, weights)
    use = delta != 0.0
    if not use.any():
        return np.full(len(Xte), 0.5)
    cost_weights = np.abs(delta[use])
    if weights is not None:
        cost_weights *= weights[use]
    return _predict_lgbm_target(Xtr.iloc[use], delta[use] > 0.0, Xte, cats, cfg, cost_weights, binary=True)


# 相关度标签：S=4, A=3, B=2, C=1, D=0；label_gain 与评分口径的增益 15/7/3/1/0 一致
RANK_LABEL_GAIN = [0, 1, 3, 7, 15]


def fit_predict_rank(Xtr, ytr, Xte, cat_cols, cfg, query_tr, sample_weight=None, backend=None):
    """排序专用模型（ITER-04）。返回 (test_scores[n], 实际用到的模型名)。

    rank_model=lambdarank：LightGBM lambdarank，查询组 = query_tr（训练集的 批次|shop_main_cate），
        直接优化组内 NDCG，与分层 NDCG 的分组和增益一致；
    rank_model=regression：回归期望增益 gain/15。
    sklearn 后端没有 lambdarank，统一退回 regression（info 里会写明）。
    分数尺度无意义，pipeline 只用它的组内/全局顺序（百分位）。
    """
    import pandas as pd

    kind = cfg["rank_model"]
    backend = resolve_backend(backend or cfg["backend"])
    g, rk = cfg["gbdt"], cfg["rank"]
    keep = [c for c in Xtr.columns if Xtr[c].notna().any()]
    Xtr, Xte = Xtr[keep], Xte[keep]
    cats = [c for c in cat_cols if c in keep]
    y_gain = np.array([15.0, 7.0, 3.0, 1.0, 0.0])[ytr] / 15.0
    if backend == "xgboost":
        # ITER-37：XGBoost 排序模型。rank:ndcg 默认增益 2^rel − 1，rel = 4 − 档位编号 → 15/7/3/1/0，
        # 与 LightGBM lambdarank（RANK_LABEL_GAIN）和官方 NDCG 一致；查询组与截断位置同上
        import xgboost as xgb
        if kind != "lambdarank":
            raise ValueError("XGBoost 排序模型只支持 rank_model=lambdarank")
        codes, _ = pd.factorize(pd.Series(query_tr, dtype=object), sort=True)
        order = np.argsort(codes, kind="mergesort")
        gw = None
        if sample_weight is not None:  # XGBoost 排序任务的权重按查询组给（组内平均）
            w = np.asarray(sample_weight, dtype=float)
            gw = np.bincount(codes, weights=w) / np.bincount(codes)
        model = xgb.XGBRanker(
            objective="rank:ndcg", ndcg_exp_gain=True,
            lambdarank_pair_method="topk", lambdarank_num_pair_per_sample=rk["truncation_level"],
            n_estimators=rk["n_estimators"] or g["n_estimators"],
            learning_rate=rk["learning_rate"] or g["learning_rate"],
            max_depth=0, max_leaves=g["num_leaves"], grow_policy="lossguide", tree_method="hist",
            subsample=g["subsample"], colsample_bytree=g["colsample_bytree"], reg_lambda=g["reg_lambda"],
            random_state=cfg["seed"], n_jobs=cfg["n_threads"], verbosity=0,
        )
        model.fit(Xtr.iloc[order].values.astype(float), (4 - ytr)[order], qid=codes[order], sample_weight=gw)
        return np.asarray(model.predict(Xte.values.astype(float)), dtype=float), "xgboost-rank-ndcg"
    if backend == "lightgbm":
        import lightgbm as lgb
        common = dict(
            n_estimators=rk["n_estimators"] or g["n_estimators"],
            learning_rate=rk["learning_rate"] or g["learning_rate"],
            num_leaves=g["num_leaves"], min_child_samples=g["min_child_samples"],
            subsample=g["subsample"], subsample_freq=1, colsample_bytree=g["colsample_bytree"],
            reg_lambda=g["reg_lambda"], random_state=cfg["seed"], n_jobs=cfg["n_threads"],
            deterministic=True, force_row_wise=True, verbose=-1,
        )
        if kind == "lambdarank":
            codes, _ = pd.factorize(pd.Series(query_tr, dtype=object), sort=True)
            order = np.argsort(codes, kind="mergesort")  # 稳定排序：同组连续、组内保持原顺序
            sizes = np.bincount(codes[order])
            sizes = sizes[sizes > 0]
            assert sizes.sum() == len(order)
            model = lgb.LGBMRanker(objective="lambdarank", label_gain=RANK_LABEL_GAIN,
                                   lambdarank_truncation_level=rk["truncation_level"], **common)
            # 权重：LightGBM 排序任务按查询组取组内平均；查询组含批次，组内权重相同
            model.fit(Xtr.iloc[order], (4 - ytr)[order], group=sizes, categorical_feature=cats,
                      sample_weight=None if sample_weight is None else np.asarray(sample_weight)[order])
            used = "lightgbm-lambdarank"
        else:
            model = lgb.LGBMRegressor(objective="regression", **common)
            model.fit(Xtr, y_gain, sample_weight=sample_weight, categorical_feature=cats)
            used = "lightgbm-regression"
        return np.asarray(model.predict(Xte), dtype=float), used
    from sklearn.ensemble import HistGradientBoostingRegressor
    mask = np.array([c in cats for c in Xtr.columns])
    model = HistGradientBoostingRegressor(
        max_iter=rk["n_estimators"] or g["n_estimators"],
        learning_rate=rk["learning_rate"] or g["learning_rate"],
        max_leaf_nodes=g["num_leaves"], min_samples_leaf=g["min_child_samples"],
        l2_regularization=g["reg_lambda"], max_features=g["colsample_bytree"],
        categorical_features=mask if mask.any() else None, early_stopping=False,
        random_state=cfg["seed"],
    )
    model.fit(Xtr.values, y_gain, sample_weight=sample_weight)
    used = "sklearn-regression" + ("(lambdarank 回退)" if kind == "lambdarank" else "")
    return np.asarray(model.predict(Xte.values), dtype=float), used
