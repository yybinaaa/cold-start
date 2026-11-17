"""默认配置。predict.py 与 experiments/validate.py 共用同一份，避免"线下一套、提交一套"。

改默认值 = 改提交行为：任何修改都要在 docs/ITERATION_LOG.md 里有对应迭代记录。
"""
import copy

FEATURE_GROUPS = [
    "item",            # 类目组 / 合作模式 / 供应商地区 / 属性数量等商品自身结构化字段
    "price",           # 价格、类目内价格分位（用 train+test 无标签特征计算）
    "attr_text",       # attr_vals 文本 → OOF 多分类逻辑回归概率
    "shop_snapshot",   # 上架当日店铺快照：评分带 / 规模带 / 旗标 / 分层 / 店龄
    "shop_hist",       # shop_hist_monthly 店铺历史（严格按批次截止）
    "category_trend",  # 类目需求指数（滞后）+ 本批供给
    "batch_context",   # 本批次无标签聚合：店铺本批上新数、类目本批占比
    "target_enc",      # 类目等低风险键的 OOF 目标编码（不含 shop_id）
]

DEFAULT_CONFIG = {
    "seed": 2026,
    "n_threads": 1,
    # auto: 装了 lightgbm 就用 lightgbm，否则 sklearn HistGradientBoosting
    "backend": "auto",
    "feature_groups": list(FEATURE_GROUPS),
    # 训练样本的店铺历史额外滞后几个批次（0 = 取本批次行，即"上架前一刻"的历史）。
    # 隐藏榜 B07 只能看到 B05 末状态（比上架前一刻旧一批），用 1 可让训练分布对齐隐藏榜。
    "train_hist_lag": 0,
    # 随机把这部分训练样本的店铺历史抹成"无历史"，逼模型学会不靠历史判断
    "cold_mask_frac": 0.0,
    "oof_folds": 5,
    "te_smoothing": 20.0,
    "text": {"min_df": 3, "C": 0.5, "max_iter": 2000},
    "gbdt": {
        "n_estimators": 400,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 40,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    },
    # 放行条件：E[驳回代价] - E[放行代价] >= decision_margin（0 = 纯贝叶斯决策）
    "decision_margin": 0.0,
    # ---- ITER-02 引入的开关，ITER-03 默认采用 vector 决策校准 ----
    # 多种子平均：第 i 个子模型 seed = seed + 1000·i（同时改变 OOF 切分与 GBDT 随机性），概率取平均
    "n_bags": 1,
    # OOF 切分方式（目标编码与文本共用）：random | group_shop_batch | group_shop
    "oof_scheme": "random",
    # 文本测试集概率：refit（全量重拟合）| fold_avg（K 个折内模型平均）
    "text_test": "refit",
    # 决策用概率的校准：none | bias（各档偏置，处理先验漂移）| vector（温度 + 各档偏置）
    "calibration": "vector",
    # 决策阈值：fixed（用 decision_margin）| nested（在训练集内部的嵌套时间预测上选代价最小的阈值）
    "margin_mode": "fixed",
    "calib": {
        # 嵌套时间切分：预测训练集里的批次 k 时，用 batch <= k-1-gap 训练、测试样本店铺历史滞后 gap 批
        "gap": 0,
        "min_train_batches": 1,
        "n_bags": 1,             # 嵌套子模型的种子数（控制耗时）
        "apply_to_score": False,  # True 时排序分也用校准后的概率；默认只校准决策
        "margin_lo": -2.0,
        "margin_hi": 2.0,
        "margin_step": 0.05,
    },
}

CHOICES = {
    "backend": ("auto", "lightgbm", "sklearn"),
    "oof_scheme": ("random", "group_shop_batch", "group_shop"),
    "text_test": ("refit", "fold_avg"),
    "calibration": ("none", "bias", "vector"),
    "margin_mode": ("fixed", "nested"),
}


def make_config(overrides=None):
    """深拷贝默认配置并应用覆盖项；overrides 支持 'gbdt.num_leaves' 这种点号路径。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    for key, val in (overrides or {}).items():
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        if parts[-1] not in node:
            raise KeyError("未知配置项: %s" % key)
        node[parts[-1]] = val
    unknown = [g for g in cfg["feature_groups"] if g not in FEATURE_GROUPS]
    if unknown:
        raise KeyError("未知特征组: %s" % unknown)
    for key, allowed in CHOICES.items():
        if cfg[key] not in allowed:
            raise ValueError("%s=%r 不在可选值 %s 中" % (key, cfg[key], allowed))
    if int(cfg["n_bags"]) < 1 or int(cfg["calib"]["n_bags"]) < 1:
        raise ValueError("n_bags 必须 >= 1")
    return cfg
