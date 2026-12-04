"""默认配置。predict.py 与 experiments/validate.py 共用同一份，避免"线下一套、提交一套"。

改默认值 = 改提交行为：任何修改都要在 docs/ITERATION_LOG.md 里有对应迭代记录。
"""
import copy
import math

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

# 可选特征组：默认不启用，用 validate.py --add-groups 或 feature_groups 覆盖打开
OPTIONAL_FEATURE_GROUPS = [
    "shop_hist_delta",  # ITER-06：店铺历史动态（命中率 / GMV 相对上次快照的变化、最近一批新上款数）
    "shop_price",       # ITER-10：店铺价格定位（同店、batch ≤ 当前批次的有价商品），价格缺失的商品也能拿到
    # ITER-33：
    "shop_past_tiers",     # 本店更早批次训练商品的完整档位分布（历史表只给 S/A 命中率分档）
    "attr_twin",           # 属性原文（词集合）完全相同的更早商品的档位，含"别家店的同款"；本批同款数
    "batch_shop_profile",  # 本店本批上新行为（类目数、每类目款数、有参照价比例、平均属性种类），无标签
    # ITER-38：
    "ct_ratio",      # 类目需求 / 供给比 log1p(demand_index) − log1p(supply_count)（当期），B01 缺失保留
    "ct_ratio_rel",  # 该比值的同批相对位置：本批全部类目内分位、同批同 shop_main_cate 商品内分位
    "shop_knn",      # ITER-39：相似店铺
    "item_knn",      # ITER-39：相似历史商品
    "shop_type",     # ITER-39：同类店铺档位编码 / 历史快照
]

DEFAULT_CONFIG = {
    "seed": 2026,
    "n_threads": 1,
    # auto: 装了 lightgbm 就用 lightgbm，否则 sklearn HistGradientBoosting
    "backend": "auto",
    "feature_groups": list(FEATURE_GROUPS),
    "s2s_vec": "mix",
    "s2s_k": 20,
    "s2s_output": "mean",
    "s2s_scope": "all",
    "i2i_k": 30,
    "knn_mode": "time",
    "st_variant": "all",
    "st_key": "k2",
    "st_min_shops": 3,
    "st_lab_scope": "all",
    "st_hist_mode": "cols",
    "st_scope": "all",  # ITER-41：cold 时只保留上架时无历史的商品的 st_* 列
    # 训练样本的店铺历史额外滞后几个批次（0 = 取本批次行，即"上架前一刻"的历史）。
    # 隐藏榜 B07 只能看到 B05 末状态（比上架前一刻旧一批），用 1 可让训练分布对齐隐藏榜。
    "train_hist_lag": 0,
    # 随机把这部分训练样本的店铺历史抹成"无历史"，逼模型学会不靠历史判断
    "cold_mask_frac": 0.0,
    # ITER-10：价格分位 / 类目中位价的参照样本。
    #   all  = train+test 全部批次（ITER-09 及以前的行为）。对训练商品会用到更晚批次商品的价格，
    #          与 README §7"无标签特征工程只能取 batch ≤ 当前批次的行"的字面要求不符；
    #   asof = 对批次 Bk 的商品只用 listing_batch ≤ Bk 的商品做参照（ITER-11 默认：合规修复）。
    "price_ref": "asof",
    # ITER-10：构建完特征后按列名精确去掉的特征（名字必须存在，防止拼错后静默无效）
    "drop_features": [],
    # ITER-15：新店（上架时店铺历史为空）的价格数值列处理（作用于全部模型）。
    #   keep = 原行为；
    #   mask = 训练与预测两侧统一把这些商品的 4 个价格数值列置空，只保留 has_price_ref。
    #          依据：价格数值对新店排序有害（F49、ITER-13），而"有无参照价"对新店仍有用；
    #   mask_new = 同 mask，但最早一批（B01）不置空——B01 所有店铺都"没有历史"，是时间起点的假象。
    "cold_price_mode": "keep",
    # ITER-15：只作用于排序模型（lambdarank）输入的新店价格置空。五分类模型（决策 + 一半排序分）不受影响。
    #   keep = 原行为；mask_new = 排序模型训练 / 预测两侧把新店商品（定义同 cold_price_mode=mask_new）的
    #   4 个价格数值列置空，只保留 has_price_ref。依据：cold_price_mode=mask_new 排序变好、新店决策变差（F63）。
    #   ITER-17 起默认 mask_new（官方五种子 +0.002956，5/5，hidden +0.003756，决策逐位不变；F65、F69）。
    "rank_cold_price_mode": "mask_new",
    # ITER-19：价格相对位置列的缺失填补（默认不填，交给树模型原生处理缺失）。
    #   price_fill_cols：PRICE_FILL_COLS 的子集；price_fill_method：median / mean / p25 / p75（全体有值商品，按批次截止）、
    #   cate_median（同类目 cate_code 有值商品的中位数，按批次截止；ITER-23）
    #   或 shop_mean（同店有值商品的均值，按批次截止；同店无有值商品的保持缺失）。
    "price_fill_cols": [],
    "price_fill_method": "median",
    #   price_fill_scope：all = 所有缺失商品都填；warm = 只填有历史店铺的商品，新店商品保持缺失。
    "price_fill_scope": "all",
    # ITER-21：老店（上架时店铺有历史）的决策改用另一套五分类模型。字典里是相对当前配置的覆盖项
    #   （顶层键，如 {"price_fill_cols": [...], "price_fill_method": "shop_mean"}）。用这套配置另训五分类
    #   模型 + 嵌套校准，只替换老店商品的放行 / 驳回；排序分和新店决策与当前默认逐位相同。空 = 不启用。
    "warm_decision_overrides": {
        "price_fill_cols": ["price_pct_cate", "log_price_rel_cate", "price_pct_group"],
        "price_fill_method": "shop_mean",
        "feature_groups": ["item", "price", "shop_snapshot", "shop_hist", "category_trend", "batch_context", "target_enc"],
        "n_bags": 3,
    },
    # ITER-32：老店决策模型只对"测试商品上架批次 − 训练集最晚批次 ≥ 该值"的商品启用。
    #   0 = 一律启用（ITER-30 行为）；2 = 只在隔两批时启用（终评隐藏集 B07 / 验证 hidden 场景），
    #   隔一批（公开集 B06 / 验证 public 场景）时不训练老店模型、沿用主模型决策。
    "warm_decision_min_gap": 2,
    # ITER-35：模型侧开关（全部默认关闭 = 原行为）
    #   rank_extra_groups：只加进 LambdaRank 输入的特征组；五分类模型、期望增益与决策逐位不变
    #   rank_text_top_values：>0 时 LambdaRank 输入另加最高频 k 个属性值的 0/1 列（同 text.top_values）
    #   sample_weight_decay：训练行权重 = decay ** (训练集最晚批次 − 本行批次)，越新越重；1.0 = 不加权
    #   cold_decision_overrides：新店商品（上架时店铺无历史）的决策改用这套覆盖项训练的五分类模型
    #       （自带嵌套校准，用法同 warm_decision_overrides；排序分与老店决策不变）
    #   xgb_bags：在 n_bags 个 LightGBM 五分类之外再平均几个 XGBoost 五分类（只进概率，不进 LambdaRank）
    "rank_extra_groups": [],
    "rank_extra_cold_only": False,  # ITER-41：只在新店商品上保留排序专用组的新增列
    "rank_text_top_values": 0,
    "sample_weight_decay": 1.0,
    "cold_sample_weight": 1.0,  # ITER-42：仅主 LightGBM 五分类给新店训练行加权
    "train_rows": "all",  # 新店专用模型可覆盖为 cold
    "cold_finetune": {"rounds": 0, "base": "all", "lr_scale": 0.5},
    "cold_decision_overrides": {},
    "cold_score_overrides": {},  # ITER-41：用另一组五分类模型替换新店商品的期望增益
    "xgb_bags": 3,
    # ITER-36：True 时 xgb_bags 个 XGBoost 只进排序分的期望增益部分；决策链路（主模型校准、嵌套、
    #   老店 / 新店模型）都只用 LightGBM。ITER-35：XGBoost 让排序 +0.0036（5/5）但老店决策 −0.0199（0/5）
    "xgb_score_only": True,
    # ITER-37：再加几个 XGBoost 排序模型（rank:ndcg），与各袋 LambdaRank 的百分位一起平均成排序分的另一半；
    #   只进排序分，五分类与决策不变
    "xgb_rank_bags": 0,
    "oof_folds": 5,
    "te_smoothing": 20.0,
    # ITER-15：额外的目标编码键——把"有无站内参照价"（has_price_ref）拼进键里，让各类目在
    # 有 / 无参照价两种状态下各有一个档位先验。可选：smc_fm_hpr / cg_fm_hpr / cate_hpr（见 TE_EXTRA_KEYS）
    "te_extra_keys": [],
    # analyzer（ITER-04）：token = 按"；"切出的整段属性词（原行为）| char = 字符 2–3 gram | token_char = 两者拼接
    "text": {"min_df": 3, "C": 0.5, "max_iter": 2000, "analyzer": "token", "char_min_df": 5,
             "char_max_features": 60000,
             # ITER-28：属性文本的更细表示（全部默认关闭 = 原行为：只有 5 个档位概率 + 期望增益）
             #   svd_dims：TF-IDF 降到 k 维直接作数值特征（txt_svd_*）；0 = 不加
             #   top_values：最高频的 k 个属性值各做一列 0/1（txt_v###）；0 = 不加
             #   by_group：按类目组分开训练文本模型（训练文本行 ≥ group_min_rows 的组），其余组用全局模型
             #   residual：文本概率减去类目先验（te_cate），只留"类目之外"的部分（txt_res_g / txt_res_sa）
             "svd_dims": 0, "top_values": 0, "by_group": False, "group_min_rows": 600, "residual": False},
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
    "n_bags": 5,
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
        "segment_by": "fulfillment",  # ITER-42：cold 或 cold_fulfillment 启用新店分组校准
        "margin_lo": -2.0,
        "margin_hi": 2.0,
        "margin_step": 0.05,
    },
    # ---- ITER-04 引入的开关，ITER-05 采用 50% LambdaRank 排序混合 ----
    # 决策校准按合作模式分组：none（全体一个校准器）| fulfillment（全托管 / 非全托管各一个）
    "calib_by": "none",
    "calib_min_rows": 500,  # 某组嵌套样本少于此数时该组退回全体校准器
    # 排序专用模型：none（排序分 = 五分类期望增益，原行为）| lambdarank | regression
    "rank_model": "lambdarank",
    # 排序分 = rank_weight·百分位(排序模型) + (1-rank_weight)·百分位(期望增益)；rank_model=none 时不生效
    "rank_weight": 0.5,
    # ITER-25：新店商品（上架时店铺无历史）单独的排序权重。None = 与 rank_weight 相同。
    #   新店的排序分 = rank_weight_cold·百分位(LambdaRank) + (1−rank_weight_cold)·百分位(期望增益)；
    #   依据：LambdaRank 已看不到新店价格数值（ITER-17），期望增益那一半仍看得到（F72/F73）。只影响排序。
    "rank_weight_cold": None,
    # ITER-40：先验偏移、有序概率、增益回归、直接代价模型。
    "label_shift": {"mode": "none", "source_prior": "nested", "shrink": 1.0,
                    "apply_to_score": False, "max_iter": 100, "tol": 1e-6},
    "ord_bags": 0,
    "ord_dec": False,
    "reg_score_weight": 0.0,
    "cs_decision": {"mode": "none", "scope": "all", "threshold": "fixed", "bags": 3},
    # ITER-25：新店商品单独的放行阈值。None = 与全局 decision_margin 相同；数值 = 固定阈值；
    #   "nested" = 在训练集内部嵌套时间预测的新店行上选代价最小的阈值（网格同 calib.margin_lo/hi/step）。
    #   放行条件：E[驳回代价] − E[放行代价] ≥ 阈值；正值更严格。只影响新店决策。
    "cold_decision_margin": None,
    "rank": {
        "n_estimators": None,      # None = 沿用 gbdt.n_estimators
        "learning_rate": None,     # None = 沿用 gbdt.learning_rate
        "truncation_level": 100,   # lambdarank 截断位置，与 NDCG@100 对齐
        # 查询组（ITER-06）：batch_cate = 批次×shop_main_cate（与分层 NDCG 一致，ITER-05 默认）
        #                   batch      = 整个批次（分数跨类目可比，与跨类目成池的新店 NDCG 一致）
        "query": "batch_cate",
    },
}

# ITER-15：可选的额外目标编码键（has_price_ref 交叉）
TE_EXTRA_KEYS = ("smc_fm_hpr", "cg_fm_hpr", "cate_hpr")

CHOICES = {
    "backend": ("auto", "lightgbm", "sklearn"),
    "oof_scheme": ("random", "group_shop_batch", "group_shop"),
    "text_test": ("refit", "fold_avg"),
    "calibration": ("none", "bias", "vector"),
    "margin_mode": ("fixed", "nested"),
    "calib_by": ("none", "fulfillment"),
    "rank_model": ("none", "lambdarank", "regression"),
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
    unknown = [g for g in cfg["feature_groups"] if g not in FEATURE_GROUPS + OPTIONAL_FEATURE_GROUPS]
    if unknown:
        raise KeyError("未知特征组: %s" % unknown)
    if cfg["price_ref"] not in ("all", "asof"):
        raise ValueError("price_ref=%r 不在 all / asof 中" % cfg["price_ref"])
    if not isinstance(cfg["drop_features"], list):
        raise ValueError("drop_features 必须是列名列表")
    if cfg["cold_price_mode"] not in ("keep", "mask", "mask_new"):
        raise ValueError("cold_price_mode=%r 不在 keep / mask / mask_new 中" % cfg["cold_price_mode"])
    if cfg["rank_cold_price_mode"] not in ("keep", "mask_new"):
        raise ValueError("rank_cold_price_mode=%r 不在 keep / mask_new 中" % cfg["rank_cold_price_mode"])
    from .features import PRICE_FILL_COLS, PRICE_FILL_METHODS
    bad_pf = [c for c in cfg["price_fill_cols"] if c not in PRICE_FILL_COLS]
    if not isinstance(cfg["price_fill_cols"], list) or bad_pf:
        raise ValueError("price_fill_cols 必须是 %s 中的列表，收到 %r" % (PRICE_FILL_COLS, cfg["price_fill_cols"]))
    if cfg["price_fill_method"] not in PRICE_FILL_METHODS:
        raise ValueError("price_fill_method=%r 不在 %s 中" % (cfg["price_fill_method"], PRICE_FILL_METHODS))
    if cfg["price_fill_scope"] not in ("all", "warm"):
        raise ValueError("price_fill_scope=%r 不在 all / warm 中" % cfg["price_fill_scope"])
    override_keys = ("warm_decision_overrides", "cold_decision_overrides", "cold_score_overrides")
    for key in override_keys:
        opts = cfg[key]
        if not isinstance(opts, dict):
            raise ValueError("%s 必须是字典，收到 %r" % (key, opts))
        bad = [k for k in opts if k not in DEFAULT_CONFIG or k in override_keys or k == "warm_decision_min_gap"]
        if bad:
            raise ValueError("%s 里有未知或不允许的键: %s" % (key, bad))
        if opts:
            # 递归验证覆盖项，同时清空所有覆盖字典，允许它们有非空默认值。
            make_config(dict(opts, **{k: {} for k in override_keys}))
    mg = cfg["warm_decision_min_gap"]
    if isinstance(mg, bool) or not isinstance(mg, int) or mg < 0:
        raise ValueError("warm_decision_min_gap 必须是 >= 0 的整数，收到 %r" % (mg,))
    # ITER-35
    reg = cfg["rank_extra_groups"]
    if not isinstance(reg, list) or [g for g in reg if g not in FEATURE_GROUPS + OPTIONAL_FEATURE_GROUPS]:
        raise ValueError("rank_extra_groups 必须是特征组列表，收到 %r" % (reg,))
    if not isinstance(cfg["rank_extra_cold_only"], bool):
        raise ValueError("rank_extra_cold_only 必须是 true / false")
    rtv = cfg["rank_text_top_values"]
    if isinstance(rtv, bool) or not isinstance(rtv, int) or not 0 <= rtv <= 300:
        raise ValueError("rank_text_top_values 必须是 0–300 的整数，收到 %r" % (rtv,))
    swd = cfg["sample_weight_decay"]
    if isinstance(swd, bool) or not isinstance(swd, (int, float)) or not 0.0 < float(swd) <= 1.0:
        raise ValueError("sample_weight_decay 必须在 (0, 1]，收到 %r" % (swd,))
    weight = cfg["cold_sample_weight"]
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight < 1 or not math.isfinite(weight):
        raise ValueError("cold_sample_weight 必须是有限且 >= 1 的数，收到 %r" % (weight,))
    if cfg["train_rows"] not in ("all", "cold"):
        raise ValueError("train_rows 必须是 all / cold")
    if cfg["calib"]["segment_by"] not in ("fulfillment", "cold", "cold_fulfillment"):
        raise ValueError("calib.segment_by 必须是 fulfillment / cold / cold_fulfillment")
    ft = cfg["cold_finetune"]
    if not isinstance(ft, dict) or "rounds" not in ft or set(ft) - {"rounds", "base", "lr_scale"}:
        raise ValueError("cold_finetune 需要 rounds，可选 base 和 lr_scale")
    if isinstance(ft["rounds"], bool) or not isinstance(ft["rounds"], int) or ft["rounds"] < 0:
        raise ValueError("cold_finetune.rounds 必须是 >= 0 的整数")
    if ft.get("base", "all") not in ("all", "warm"):
        raise ValueError("cold_finetune.base 必须是 all / warm")
    scale = ft.get("lr_scale", 0.5)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not 0 < scale <= 1:
        raise ValueError("cold_finetune.lr_scale 必须在 (0, 1]")
    if ft["rounds"] and (cfg["backend"] == "sklearn" or cfg["train_rows"] != "all"):
        raise ValueError("cold_finetune 需要 LightGBM 和完整的训练窗口")
    xb = cfg["xgb_bags"]
    if isinstance(xb, bool) or not isinstance(xb, int) or xb < 0:
        raise ValueError("xgb_bags 必须是 >= 0 的整数，收到 %r" % (xb,))
    xr = cfg["xgb_rank_bags"]
    if isinstance(xr, bool) or not isinstance(xr, int) or xr < 0:
        raise ValueError("xgb_rank_bags 必须是 >= 0 的整数，收到 %r" % (xr,))
    if xr > 0 and cfg["rank_model"] != "lambdarank":
        raise ValueError("xgb_rank_bags 只支持 rank_model=lambdarank")
    if not isinstance(cfg["xgb_score_only"], bool):
        raise ValueError("xgb_score_only 必须是 true / false，收到 %r" % (cfg["xgb_score_only"],))
    if cfg["xgb_score_only"] and cfg["calib"]["apply_to_score"]:
        raise ValueError("xgb_score_only 与 calib.apply_to_score 不能同时打开")
    bad_te = [k for k in cfg["te_extra_keys"] if k not in TE_EXTRA_KEYS]
    if not isinstance(cfg["te_extra_keys"], list) or bad_te:
        raise ValueError("te_extra_keys 必须是 %s 中的列表，收到 %r" % (TE_EXTRA_KEYS, cfg["te_extra_keys"]))
    for key, allowed in CHOICES.items():
        if cfg[key] not in allowed:
            raise ValueError("%s=%r 不在可选值 %s 中" % (key, cfg[key], allowed))
    if int(cfg["n_bags"]) < 1 or int(cfg["calib"]["n_bags"]) < 1:
        raise ValueError("n_bags 必须 >= 1")
    tx = cfg["text"]
    for key, hi in (("svd_dims", 64), ("top_values", 300)):
        v = tx[key]
        if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= hi:
            raise ValueError("text.%s 必须是 0–%d 的整数，收到 %r" % (key, hi, v))
    for key in ("by_group", "residual"):
        if not isinstance(tx[key], bool):
            raise ValueError("text.%s 必须是 true / false，收到 %r" % (key, tx[key]))
    if cfg["text"]["analyzer"] not in ("token", "char", "token_char"):
        raise ValueError("text.analyzer=%r 不在 token / char / token_char 中" % cfg["text"]["analyzer"])
    if not 0.0 <= float(cfg["rank_weight"]) <= 1.0:
        raise ValueError("rank_weight 必须在 [0, 1]")
    rwc = cfg["rank_weight_cold"]
    if rwc is not None and not (isinstance(rwc, (int, float)) and 0.0 <= float(rwc) <= 1.0):
        raise ValueError("rank_weight_cold 必须是 None 或 [0, 1] 内的数，收到 %r" % (rwc,))
    cdm = cfg["cold_decision_margin"]
    if cdm is not None and cdm != "nested" and not isinstance(cdm, (int, float)):
        raise ValueError("cold_decision_margin 必须是 None、数值或 \"nested\"，收到 %r" % (cdm,))
    if cfg["rank"]["query"] not in ("batch_cate", "batch"):
        raise ValueError("rank.query=%r 不在 batch_cate / batch 中" % cfg["rank"]["query"])
    ls, cs = cfg["label_shift"], cfg["cs_decision"]
    for name, settings in (("label_shift", ls), ("cs_decision", cs)):
        if not isinstance(settings, dict) or settings.keys() != DEFAULT_CONFIG[name].keys():
            raise ValueError("%s 必须包含 %s" % (name, sorted(DEFAULT_CONFIG[name])))
    for key, value, choices in (
        ("label_shift.mode", ls["mode"], ("none", "global", "segment")),
        ("label_shift.source_prior", ls["source_prior"], ("nested", "train")),
        ("cs_decision.mode", cs["mode"], ("none", "binary", "reg")),
        ("cs_decision.scope", cs["scope"], ("all", "cold")),
        ("cs_decision.threshold", cs["threshold"], ("fixed", "nested")),
    ):
        if value not in choices:
            raise ValueError("%s=%r 不在可选值 %s 中" % (key, value, choices))
    for key, value, minimum in (("ord_bags", cfg["ord_bags"], 0), ("label_shift.max_iter", ls["max_iter"], 1),
                                ("cs_decision.bags", cs["bags"], 1)):
        if type(value) is not int or value < minimum:
            raise ValueError("%s 必须是 >= %d 的整数" % (key, minimum))
    for key, value in (("label_shift.shrink", ls["shrink"]), ("reg_score_weight", cfg["reg_score_weight"])):
        if type(value) not in (float, int) or not 0.0 <= value <= 1.0:
            raise ValueError("%s 必须在 [0, 1]" % key)
    if type(ls["tol"]) not in (float, int) or not 0.0 < ls["tol"] < float("inf"):
        raise ValueError("label_shift.tol 必须是有限的正数")
    if not isinstance(cfg["ord_dec"], bool) or not isinstance(ls["apply_to_score"], bool):
        raise ValueError("ord_dec / label_shift.apply_to_score 必须是 true / false")
    if cfg["ord_dec"] and cfg["ord_bags"] == 0:
        raise ValueError("ord_dec 要求 ord_bags > 0")
    for key, choices in (
        ("s2s_vec", ("snap", "mix")), ("s2s_output", ("mean", "tiers")), ("s2s_scope", ("all", "cold")),
        ("knn_mode", ("time", "oof")), ("st_variant", ("lab", "hist", "all")), ("st_key", ("k2", "k1")),
        ("st_lab_scope", ("all", "new")), ("st_hist_mode", ("cols", "fill")), ("st_scope", ("all", "cold")),
    ):
        if cfg[key] not in choices:
            raise ValueError("%s=%r 不在可选值 %s 中" % (key, cfg[key], choices))
    for key in ("s2s_k", "i2i_k", "st_min_shops"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError("%s 必须是正整数" % key)
    return cfg
