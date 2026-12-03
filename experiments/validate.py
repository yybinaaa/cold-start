#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""时间切分验证（按批次，用过去预测未来），评分口径直接复用仓库根目录的 evaluate.py。

两种场景：
  public : 训练 = listing_batch < Bv；测试 = Bv；测试样本店铺历史取 Bv 行（上架前一刻）。
           对应公开榜（训练 B01–B05 → 预测 B06）。
  hidden : 训练 = listing_batch <= Bv-2（跳过 Bv-1，模拟 B06 标签不可见）；测试 = Bv；
           测试样本店铺历史取 Bv-1 行（再旧一批）。对应隐藏榜（训练 B01–B05 → 预测 B07，
           沙箱里 B07 的店铺历史 = B05 末状态）。
  两种场景下 category_trend 都截到 batch <= Bv，冷启动池 = 店铺不在训练集里的商品。

用法：
  python3 experiments/validate.py --tag ITER00_ref_floor --method floor
  python3 experiments/validate.py --tag ITER00_model --method model
  python3 experiments/validate.py --tag X --set train_hist_lag=1 --set gbdt.num_leaves=15
  python3 experiments/validate.py --tag X --drop-groups shop_hist,attr_text

结果写到 experiments/results/<tag>.json，并打印可直接贴进 docs/ITERATION_LOG.md 的表格行。
真值只在内存里使用，不落盘（--save-pred 只保存预测，不含 tier）。
"""
import os

# 与 predict.py 一致：单线程（确定性 + 多个实验并行时不互相抢核）
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import evaluate as ev  # noqa: E402  官方口径
from coldstart import pipeline  # noqa: E402
from coldstart.config import FEATURE_GROUPS, OPTIONAL_FEATURE_GROUPS, make_config  # noqa: E402
from coldstart.data import GAIN, TIERS, batch_name, batch_num, load_package  # noqa: E402
from coldstart.features import TIER_TO_Y, no_hist_rows  # noqa: E402

SCENARIO_WEIGHT = {"public": 0.3, "hidden": 0.7}


# ---------------------------------------------------------------- 切分
def make_split(pkg, val_batch, scenario):
    tr_all = pkg["train"]
    v = int(val_batch[1:])
    last_train = v - 1 if scenario == "public" else v - 2
    if last_train < 1:
        raise ValueError("%s 场景下 %s 没有可用训练批次" % (scenario, val_batch))
    b = batch_num(tr_all["listing_batch"].values).values
    train = tr_all[b <= last_train].reset_index(drop=True)
    test_full = tr_all[b == v].reset_index(drop=True)
    truth = dict(zip(test_full["item_id"], test_full["tier"]))
    test = test_full.drop(columns=["tier"])
    aux = {
        "shop": pkg["shop"],
        "shop_hist": pkg["shop_hist"][batch_num(pkg["shop_hist"]["batch"].values).values <= v]
        .reset_index(drop=True),
        "cat_trend": pkg["cat_trend"][batch_num(pkg["cat_trend"]["batch"].values).values <= v]
        .reset_index(drop=True),
    }
    test_hist_lag = 0 if scenario == "public" else 1
    return train, test, truth, aux, test_hist_lag


# ---------------------------------------------------------------- 参照方法
def predict_floor(test):
    full = (test["fulfillment_mode"] == "全托管").values
    return pd.DataFrame({"item_id": test["item_id"].values,
                         "score": full.astype(float),
                         "decision": np.where(full, "放行", "驳回")})


def predict_cate_prior(train, test):
    """与 baseline.py 同口径：按 shop_main_cate 的档位分布打分（分数保留 4 位，含同分）。"""
    out = []
    grp = train.assign(g=train["shop_main_cate"].replace("", "ALL")).groupby("g")["tier"]
    dists = {g: s.value_counts(normalize=True).reindex(TIERS, fill_value=0.0) for g, s in grp}
    default = train["tier"].value_counts(normalize=True).reindex(TIERS, fill_value=0.0)
    for i, g in zip(test["item_id"], test["shop_main_cate"].replace("", "ALL")):
        p = dists.get(g, default)
        score = round(sum(p[t] * GAIN[t] for t in TIERS) / 15.0, 4)
        e_allow = 2 * p["B"] + 3 * p["C"] + 4 * p["D"]
        e_reject = 12 * p["S"] + 8 * p["A"] + 2 * p["B"]
        out.append((i, score, "放行" if e_allow <= e_reject else "驳回"))
    return pd.DataFrame(out, columns=["item_id", "score", "decision"])


# ---------------------------------------------------------------- 评分
def official_metrics(pred, truth, test, train):
    """调用 evaluate.py 的函数，口径与 evaluate.py 命令行逐项一致。"""
    score = dict(zip(pred["item_id"], pred["score"].astype(float)))
    decision = dict(zip(pred["item_id"], pred["decision"]))
    group = dict(zip(test["item_id"], test["shop_main_cate"].replace("", "ALL")))
    warm = set(train["shop_id"])
    is_cold = {i: s not in warm for i, s in zip(test["item_id"], test["shop_id"])}
    floor_dec = ev.floor_decisions(test.to_dict("records"))
    strat, _, per, skipped = ev.eval_stratified(truth, score, group)
    cold = ev.eval_cold(truth, score, is_cold)
    avg_loss, dec, dec_raw, anchors, floor_loss, _, _ = ev.eval_decision(
        truth, decision, score, floor_dec)
    cold_adj = cold[3] if cold else 0.0
    ndcg_part = (1 - ev.COLD_WEIGHT) * strat + ev.COLD_WEIGHT * cold_adj if cold else strat
    total = 0.6 * ndcg_part + 0.4 * dec
    m = {
        "total": total, "ndcg_part": ndcg_part, "ndcg_strat": strat, "ndcg_cold": cold_adj,
        "dec_score": dec, "dec_raw": dec_raw, "avg_loss": avg_loss, "floor_loss": floor_loss,
        "best_loss": anchors[2], "allow_rate": float(np.mean(pred["decision"] == "放行")),
        "n": len(truth), "n_cold": cold[0] if cold else 0,
    }
    # 诊断：S+A 二分类 AUC（全体 / 老店 / 新店），不计分
    ids = list(truth)
    ysa = np.array([truth[i] in ("S", "A") for i in ids])
    sc = np.array([score[i] for i in ids])
    cmask = np.array([is_cold[i] for i in ids])
    for name, mk in (("auc_sa", np.ones_like(cmask)), ("auc_sa_warm", ~cmask), ("auc_sa_cold", cmask)):
        yy = ysa[mk.astype(bool)]
        m[name] = float(roc_auc_score(yy, sc[mk.astype(bool)])) if 0 < yy.sum() < len(yy) else None
    # 诊断（ITER-08）：新店 / 老店分开的决策代价，不计分。
    # dec_sub = (地板代价 − 平均代价) / (地板代价 − 最优代价)，与官方决策增量同口径但**不截断到 0**，
    # 以便看出某组信号让哪个子集的决策跌破地板。
    for name, want_cold in (("cold", True), ("warm", False)):
        sub = {i: t for i, t in truth.items() if is_cold[i] == want_cold}
        if not sub:
            continue
        avg_s, _, _, anc_s, floor_s, _, _ = ev.eval_decision(sub, decision, score, floor_dec)
        span = floor_s - anc_s[2]
        m["dec_sub_" + name] = (floor_s - avg_s) / span if span > 1e-9 else None
        m["avg_loss_" + name] = avg_s
        m["allow_rate_" + name] = float(np.mean([decision[i] == "放行" for i in sub]))
    m["per_group"] = {g: {"n": v[3], "adj": v[2]} for g, v in per.items() if g not in skipped}
    return m


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def lib_versions():
    vers = {"python": sys.version.split()[0]}
    for mod in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "xgboost"):
        try:
            vers[mod] = __import__(mod).__version__
        except ImportError:
            vers[mod] = None
    return vers


def parse_set(items):
    out = {}
    for s in items or []:
        k, v = s.split("=", 1)
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def label_shift_diagnostics(report, truth, test, aux, lag):
    """Compare estimated priors with validation labels after prediction."""
    y = np.array([TIER_TO_Y[truth[item]] for item in test["item_id"]])
    if any("cold" in part or "warm" in part for part in report.values()):
        cold = no_hist_rows(test, aux, np.full(len(test), lag, dtype=float), exclude_first_batch=False)
        segments = np.where(cold, "cold", "warm")
    else:
        segments = np.full(len(test), "global")
    batches = test["listing_batch"].values
    details = {}
    target_l1, source_l1 = 0.0, 0.0
    for batch, parts in report.items():
        details[batch] = {}
        for segment, est in parts.items():
            mask = (batches == batch) & (segments == segment)
            n = int(mask.sum())
            if n != est["n"] or n == 0:
                raise ValueError("label_shift segment size mismatch: %s / %s" % (batch, segment))
            observed = np.bincount(y[mask], minlength=len(TIERS)) / n
            lt = float(np.abs(observed - est["target_prior"]).sum())
            ls = float(np.abs(observed - est["source_prior"]).sum())
            details[batch][segment] = dict(est, target_l1=lt, source_l1=ls, observed_prior=observed.tolist())
            target_l1 += lt * n
            source_l1 += ls * n
    return {"batches": details, "target_l1": target_l1 / len(y), "source_l1": source_l1 / len(y)}


def evaluate_split(pkg, method, cfg, seed, scenario, batch, record_proba_digest=False, record_score_digest=False):
    train, test, truth, aux, lag = make_split(pkg, batch, scenario)
    t0 = time.time()
    backend, run_info = None, {}
    if method == "floor":
        pred = predict_floor(test)
    elif method == "cate_prior":
        pred = predict_cate_prior(train, test)
    else:
        pred, info = pipeline.run(train, test, aux, cfg, test_hist_lag=lag)
        backend = info["backend"]
        run_info = {"margin": info["margin"], "calibration": info["calibration"],
                    "nested_batches": info["nested_batches"], "margin_stats": info.get("margin_stats")}
        for key in ("n_cold", "cold_margin", "cold_margin_stats", "cs_decision"):
            if key in info:
                run_info[key] = info[key]
        if "cold_decision" in info:
            run_info["cold_decision"] = {k: info["cold_decision"].get(k)
                                         for k in ("n_cold", "calibration", "margin")}
            if "nested_batches" in info["cold_decision"]:
                run_info["cold_decision"]["nested_batches"] = info["cold_decision"]["nested_batches"]
        if "warm_decision" in info:
            run_info["warm_decision"] = {k: info["warm_decision"].get(k)
                                         for k in ("n_warm", "calibration", "margin", "applied",
                                                   "n_applied", "min_gap", "max_gap")}
        if record_proba_digest:  # ITER-39：审计排序开关是否影响决策五档概率
            probabilities = pred[["p_" + t for t in TIERS]].to_numpy(dtype="<f8")
            run_info["proba_sha256"] = hashlib.sha256(probabilities.tobytes()).hexdigest()
        if record_score_digest:  # ITER-41：验证新店专用期望增益是否改变老店最终分数
            cold = no_hist_rows(test, aux, np.full(len(test), lag, dtype=float), exclude_first_batch=False)
            scores = pred.loc[~cold, "score"].to_numpy(dtype="<f8")
            run_info["warm_score_sha256"] = hashlib.sha256(scores.tobytes()).hexdigest()
            run_info["n_train_cold"] = int(no_hist_rows(train, aux, cfg["train_hist_lag"],
                                                        exclude_first_batch=True).sum())
    secs = time.time() - t0
    if method == "model" and "label_shift" in info:
        run_info["label_shift"] = label_shift_diagnostics(info["label_shift"], truth, test, aux, lag)
    m = official_metrics(pred, truth, test, train)
    m.update({"seed": seed, "scenario": scenario, "val_batch": batch, "n_train": len(train),
              "seconds": round(secs, 1), "run_info": run_info})
    return m, pred, backend


def summarize_results(results, scenarios, seeds):
    """Use the official scenario weights and average within scenario over folds and seeds."""
    summary = {}
    keys = ["total", "ndcg_part", "ndcg_strat", "ndcg_cold", "dec_score", "dec_raw", "auc_sa", "auc_sa_cold"]
    for sc in scenarios:
        rs = [r for r in results if r["scenario"] == sc]
        summary[sc] = {k: float(np.mean([r[k] for r in rs if r[k] is not None])) for k in keys}
    if all(s in summary for s in SCENARIO_WEIGHT):
        summary["combined_total"] = sum(SCENARIO_WEIGHT[s] * summary[s]["total"] for s in SCENARIO_WEIGHT)
        by_seed = {}
        for seed in seeds:
            by_seed[str(seed)] = sum(
                SCENARIO_WEIGHT[s] * float(np.mean([r["total"] for r in results
                                                    if r["seed"] == seed and r["scenario"] == s]))
                for s in SCENARIO_WEIGHT)
        summary["combined_by_seed"] = by_seed
        if len(seeds) > 1:
            summary["combined_seed_std"] = float(np.std(list(by_seed.values()), ddof=1))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="实验名，建议 ITERxx_简述，结果写到 experiments/results/<tag>.json")
    ap.add_argument("--method", choices=["model", "floor", "cate_prior"], default="model")
    ap.add_argument("--folds", default="B04,B05", help="验证批，逗号分隔")
    ap.add_argument("--scenarios", default="public,hidden")
    ap.add_argument("--set", action="append", help="配置覆盖，如 gbdt.num_leaves=15 / train_hist_lag=1")
    ap.add_argument("--drop-groups", default="", help="去掉的特征组，逗号分隔")
    ap.add_argument("--add-groups", default="", help="加上的可选特征组，逗号分隔（如 shop_hist_delta）")
    ap.add_argument("--drop-features", default="", help="按列名去掉的特征，逗号分隔（如 is_complete）；等价于 drop_features 配置")
    ap.add_argument("--cold-decision-set", action="append",
                    help="ITER-35：新店决策模型的覆盖项 k=v（列表值用逗号分隔），可重复")
    ap.add_argument("--warm-decision-set", action="append",
                    help="老店决策模型的配置覆盖（ITER-21），如 price_fill_method=shop_mean；"
                         "列表型配置用逗号，如 price_fill_cols=price_pct_cate,price_pct_group")
    ap.add_argument("--price-fill-cols", default="", help="填补的价格相对位置列，逗号分隔（price_pct_cate / log_price_rel_cate / price_pct_group）；等价于 price_fill_cols 配置")
    ap.add_argument("--te-extra-keys", default="", help="额外目标编码键，逗号分隔（smc_fm_hpr / cg_fm_hpr / cate_hpr）；等价于 te_extra_keys 配置")
    ap.add_argument("--src", default=ROOT)
    ap.add_argument("--save-pred", action="store_true")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "experiments", "results"))
    ap.add_argument("--record-proba-digest", action="store_true", help="审计排序开关是否影响决策五档概率")
    ap.add_argument("--record-score-digest", action="store_true", help="记录老店商品最终排序分的 SHA-256")
    ap.add_argument("--seeds", default="", help="逗号分隔的种子列表，如 1,2,3；为空则只用配置里的 seed")
    a = ap.parse_args(argv)

    overrides = parse_set(a.set)
    for k, v in list(overrides.items()):  # ITER-35：列表型配置项也可写成逗号分隔，免去命令行里的 JSON 引号
        if "." not in k and isinstance(make_config().get(k), list) and isinstance(v, str):
            overrides[k] = [c.strip() for c in v.split(",") if c.strip()]
    drop = [g for g in a.drop_groups.split(",") if g]
    add = [g for g in a.add_groups.split(",") if g]
    if drop or add:
        bad = [g for g in drop if g not in FEATURE_GROUPS] + \
              [g for g in add if g not in FEATURE_GROUPS + OPTIONAL_FEATURE_GROUPS]
        if bad:
            sys.exit("未知特征组: %s（可选 %s + %s）" % (bad, FEATURE_GROUPS, OPTIONAL_FEATURE_GROUPS))
        base = overrides.get("feature_groups", make_config()["feature_groups"])
        groups = [g for g in base if g not in drop]
        overrides["feature_groups"] = groups + [g for g in add if g not in groups]
    dropf = [c.strip() for c in a.drop_features.split(",") if c.strip()]
    if dropf:
        overrides["drop_features"] = dropf
    pfc = [c.strip() for c in a.price_fill_cols.split(",") if c.strip()]
    if pfc:
        overrides["price_fill_cols"] = pfc
    tek = [c.strip() for c in a.te_extra_keys.split(",") if c.strip()]
    if tek:
        overrides["te_extra_keys"] = tek
    if a.cold_decision_set:  # ITER-35
        cdo = {}
        for k, v in parse_set(a.cold_decision_set).items():
            if isinstance(make_config().get(k), list) and isinstance(v, str):
                v = [c.strip() for c in v.split(",") if c.strip()]
            cdo[k] = v
        overrides["cold_decision_overrides"] = cdo
    if a.warm_decision_set:
        wdo = {}
        for k, v in parse_set(a.warm_decision_set).items():
            if isinstance(make_config().get(k), list) and isinstance(v, str):
                v = [c.strip() for c in v.split(",") if c.strip()]
            wdo[k] = v
        overrides["warm_decision_overrides"] = wdo
    cfg = make_config(overrides)
    pkg = load_package(a.src)
    folds = [f.strip() for f in a.folds.split(",") if f.strip()]
    scenarios = [s.strip() for s in a.scenarios.split(",") if s.strip()]

    # --seeds：同一配置在多个种子上各跑一遍（配对多种子对比，见日志 §1.3）
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()] if a.seeds else [int(cfg["seed"])]
    if a.method != "model":
        seeds = seeds[:1]

    results, backend = [], None
    for seed in seeds:
        cfg_s = make_config(dict(overrides, seed=seed)) if a.method == "model" else cfg
        for sc in scenarios:
            for vb in folds:
                m, pred, backend = evaluate_split(pkg, a.method, cfg_s, seed, sc, vb,
                                                   a.record_proba_digest, a.record_score_digest)
                run_info = m["run_info"]
                results.append(m)
                print("[seed %d %s %s] total=%+.4f ndcg_part=%+.4f (strat %+.4f / cold %+.4f) dec=%+.4f "
                      "(raw %+.4f, allow %.2f, margin %+.2f) auc_sa=%.3f/%s cold  %.1fs"
                      % (seed, sc, vb, m["total"], m["ndcg_part"], m["ndcg_strat"], m["ndcg_cold"],
                         m["dec_score"], m["dec_raw"], m["allow_rate"], run_info.get("margin", 0.0),
                         m["auc_sa"] or float("nan"),
                         "%.3f" % m["auc_sa_cold"] if m["auc_sa_cold"] is not None else "-", m["seconds"]))
                if a.save_pred:
                    os.makedirs(os.path.join(ROOT, "experiments", "preds"), exist_ok=True)
                    pred.to_csv(os.path.join(ROOT, "experiments", "preds",
                                             "%s_s%d_%s_%s.csv" % (a.tag, seed, sc, vb)), index=False)

    summary = summarize_results(results, scenarios, seeds)

    out = {
        "tag": a.tag, "method": a.method, "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(), "backend": backend, "versions": lib_versions(),
        "folds": folds, "scenarios": scenarios, "seeds": seeds,
        "config": cfg if a.method == "model" else None,
        "summary": summary, "results": results,
    }
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, "%s.json" % a.tag)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n结果已写入 %s" % os.path.relpath(path, ROOT))

    print("\n| 实验 | backend | 场景 | 总分 | NDCG部分 | 分层 | 冷启动 | 决策增量 | 决策原始 | AUC(S+A) | AUC冷 |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sc in scenarios:
        s = summary[sc]
        print("| %s | %s | %s(%s) | %+.4f | %+.4f | %+.4f | %+.4f | %+.4f | %+.4f | %.3f | %.3f |"
              % (a.tag, backend or a.method, sc, "/".join(folds), s["total"], s["ndcg_part"], s["ndcg_strat"],
                 s["ndcg_cold"], s["dec_score"], s["dec_raw"], s["auc_sa"], s["auc_sa_cold"]))
    if "combined_total" in summary:
        print("\ncombined_total（0.3×public + 0.7×hidden）= %+.4f" % summary["combined_total"])
        if len(seeds) > 1:
            print("各种子：%s  σ=%.4f" % (", ".join("%s:%+.4f" % kv for kv in summary["combined_by_seed"].items()),
                                       summary["combined_seed_std"]))


if __name__ == "__main__":
    main()
