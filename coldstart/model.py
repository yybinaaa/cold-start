"""五分类 GBDT 后端。lightgbm（官方环境有）优先，sklearn HistGradientBoosting 兜底。

两个后端结果不会逐位相同：迭代日志里每条结果都要写明 backend。
确定性：固定 seed、单线程、lightgbm deterministic=True + force_row_wise=True。
"""
import numpy as np

from .data import TIERS


def resolve_backend(name):
    if name in ("auto", "lightgbm"):
        try:
            import lightgbm  # noqa: F401
            return "lightgbm"
        except ImportError:
            if name == "lightgbm":
                raise
    return "sklearn"


def fit_predict_proba(Xtr, ytr, Xte, cat_cols, cfg):
    """返回 (P_test[n,5], backend_name, model)。"""
    backend = resolve_backend(cfg["backend"])
    g = cfg["gbdt"]
    seed = cfg["seed"]
    # 训练集里全缺失的列没有信息（例如训练只覆盖 B01–B02 时的 ct_demand_prev），统一剔除
    keep = [c for c in Xtr.columns if Xtr[c].notna().any()]
    Xtr, Xte = Xtr[keep], Xte[keep]
    cols = list(Xtr.columns)
    if backend == "lightgbm":
        import lightgbm as lgb
        model = lgb.LGBMClassifier(
            objective="multiclass",
            n_estimators=g["n_estimators"],
            learning_rate=g["learning_rate"],
            num_leaves=g["num_leaves"],
            min_child_samples=g["min_child_samples"],
            subsample=g["subsample"],
            subsample_freq=1,
            colsample_bytree=g["colsample_bytree"],
            reg_lambda=g["reg_lambda"],
            random_state=seed,
            n_jobs=cfg["n_threads"],
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
        model.fit(Xtr, ytr, categorical_feature=[c for c in cat_cols if c in cols])
        P = model.predict_proba(Xte)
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
        model.fit(Xtr.values, ytr)
        P = model.predict_proba(Xte.values)
    full = np.zeros((len(Xte), len(TIERS)))
    full[:, model.classes_] = P
    return full, backend, model
