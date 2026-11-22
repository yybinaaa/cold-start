"""ITER-31：拆解老店决策模型（ITER-30 默认）在 B05 公开 / 隐藏场景里对老店商品决策的改变。

只读 experiments/run_iter31.sh 产出的预测（--save-pred）和结果 JSON；真值只在内存里使用，只写聚合结果
experiments/results/ITER31_diagnostics.json，并把主要表格打印成 Markdown。

对照：每个配置都与 ITER31_ref（老店决策不分开）逐商品配对。排序分和新店决策逐位相同，
所以综合分的差全部来自老店商品的决策，可以按商品拆成"放行 / 驳回翻转 × 真实档位 × 切片"。

  same_b3    老店决策用独立模型，特征不变、3 个种子（只差集成种子，噪声对照）
  fill_b3    同店均值填三列，3 个种子
  notext_b3  去属性文本组，3 个种子
  both_b3    填三列 + 去属性文本，3 个种子（= 当前默认）

拆解口径（都换算成综合分单位：Δ综合 = −Δ代价 × 0.4 / (n × (地板代价 − 最优代价))）：
  level / order  按 ref 的决策间隔排序、只把放行数改成该配置的放行数 → 放行数变化带来的部分（level）；
                 其余是同样放行数下换了哪些商品放行（order）。level + order = 总差。
  oracle         各自的排序用最优放行数时相对 ref 实际决策的收益，衡量排序本身的好坏（不受阈值影响）。
  interaction    both − fill − notext + same（逐商品），看非加性集中在哪些商品。
"""
import argparse
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate import ROOT, ev, git_commit, lib_versions, make_split, official_metrics  # noqa: E402
from coldstart.config import make_config  # noqa: E402
from coldstart.data import TIERS, batch_num, load_package, to_num  # noqa: E402
from coldstart.features import build_features, no_hist_rows  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(ROOT)
BATCH = "B05"
SCENARIOS = ("public", "hidden")
SEEDS = (1, 2, 3, 4, 5)
CONFIGS = ("same_b3", "fill_b3", "notext_b3", "both_b3")
ITER30 = {"ref": "ITER30_ref", "fill_b3": "ITER30_wd_all3_b3", "notext_b3": "ITER30_wd_notext_b3",
          "both_b3": "ITER30_wd_all3_notext_b3"}
CHECK_KEYS = ("total", "dec_score", "dec_sub_warm", "dec_sub_cold", "ndcg_part")
ALL3 = ["price_pct_cate", "log_price_rel_cate", "price_pct_group"]
ALLOW, REJECT = "放行", "驳回"
COST_A = {t: float(ev.COST[(t, ALLOW)]) for t in TIERS}
COST_R = {t: float(ev.COST[(t, REJECT)]) for t in TIERS}
BENEFIT = {t: COST_R[t] - COST_A[t] for t in TIERS}  # 放行比驳回少花的代价：S 12 / A 8 / B 0 / C −3 / D −4

SLICES = {
    "fulfillment": ["全托管", "半托管", "自运营"],
    "price_state": ["has_ref", "missing_filled", "missing_unfilled"],
    "fm_x_price": ["full|has_ref", "full|filled", "full|unfilled", "other|has_ref", "other|filled", "other|unfilled"],
    "shop_train_items": ["0", "1", "2-4", "5-19", "20+"],
    "shop_last_seen": ["1", "2", "3", "4+", "none"],
    "ref_gap": ["<=-2", "(-2,-0.5]", "(-0.5,0.5)", "[0.5,2)", ">=2"],
    "tier": list(TIERS),
    "cate_group": None,  # 动态：老店商品数最多的 6 个类目组 + 其他
}


# ---------------------------------------------------------------- 场景上下文（与种子无关）
def scenario_context(pkg, sc):
    train, test, truth, aux, lag = make_split(pkg, BATCH, sc)
    n = len(test)
    ids = test["item_id"].values
    tier = np.array([truth[i] for i in ids])
    warm = ~no_hist_rows(test, aux, np.full(n, lag, dtype=float), exclude_first_batch=False)
    official_warm = test["shop_id"].isin(set(train["shop_id"])).values

    # 价格填补是否作用到该商品（与老店模型同一配置；只算价格组，三列缺失模式相同）
    base = dict(feature_groups=["price"], warm_decision_overrides={})
    _, _, X0, _ = build_features(train, test, aux, make_config(base), test_hist_lag=lag)
    _, _, X1, _ = build_features(train, test, aux, make_config(dict(
        base, price_fill_cols=ALL3, price_fill_method="shop_mean")), test_hist_lag=lag)
    na0 = np.isnan(X0[ALL3[0]].values)
    na1 = np.isnan(X1[ALL3[0]].values)
    for c in ALL3[1:]:
        if not (np.array_equal(na0, np.isnan(X0[c].values)) and np.array_equal(na1, np.isnan(X1[c].values))):
            raise ValueError("三列价格位置的缺失 / 填补模式不一致：%s" % c)
    hpr = to_num(test["has_price_ref"]).values == 1
    if np.any(na0 & hpr):
        raise ValueError("有参照价的商品价格位置缺失，与 ITER-19 的假设不符")
    price_state = np.where(~na0, "has_ref", np.where(~na1, "missing_filled", "missing_unfilled"))

    fm = test["fulfillment_mode"].values
    full = np.where(fm == "全托管", "full", "other")

    v = int(BATCH[1:])
    b_tr = batch_num(train["listing_batch"].values).values
    g = pd.DataFrame({"shop": train["shop_id"].values, "b": b_tr}).groupby("shop")["b"]
    n_items = test["shop_id"].map(g.size()).fillna(0).astype(int).values
    last = test["shop_id"].map(g.max()).values.astype(float)
    since = v - last
    items_lab = np.select([n_items == 0, n_items == 1, n_items <= 4, n_items <= 19],
                          ["0", "1", "2-4", "5-19"], "20+")
    seen_lab = np.where(np.isnan(since), "none",
                        np.where(since >= 4, "4+", np.nan_to_num(since, nan=0).astype(int).astype(str)))

    cg = test["cate_group"].astype(str).values
    top = pd.Series(cg[warm]).value_counts()
    top = sorted(top.index[:6], key=lambda c: (-top[c], c))
    cg_lab = np.where(np.isin(cg, top), cg, "其他")

    # 档位分布漂移：老店测试商品 vs 训练集（全部 / 各批次）
    def share(t):
        s = pd.Series(t).value_counts(normalize=True)
        return {k: float(s.get(k, 0.0)) for k in TIERS}
    tr_tier = train["tier"].values
    drift = {"warm_test": share(tier[warm]), "train_all": share(tr_tier),
             "train_by_batch": {"B%02d" % k: share(tr_tier[b_tr == k]) for k in sorted(set(b_tr.tolist()))},
             "true_benefit_mean": {"warm_test": float(np.mean([BENEFIT[t] for t in tier[warm]])),
                                   "train_all": float(np.mean([BENEFIT[t] for t in tr_tier]))}}

    return {
        "train": train, "test": test, "truth": truth, "ids": ids, "tier": tier, "n": n, "warm": warm,
        "labels": {"fulfillment": fm, "price_state": price_state,
                   "fm_x_price": np.char.add(np.char.add(full.astype(str), "|"),
                                             np.where(price_state == "missing_filled", "filled",
                                                      np.where(price_state == "missing_unfilled",
                                                               "unfilled", "has_ref"))),
                   "shop_train_items": items_lab, "shop_last_seen": seen_lab, "tier": tier,
                   "cate_group": cg_lab},
        "cate_groups": top + ["其他"],
        "counts": {"n_test": n, "n_warm": int(warm.sum()), "n_warm_official": int(official_warm.sum()),
                   "n_warm_both": int((warm & official_warm).sum()),
                   "n_warm_filled": int((warm & (price_state == "missing_filled")).sum()),
                   "n_warm_unfilled": int((warm & (price_state == "missing_unfilled")).sum()),
                   "n_warm_full": int((warm & (fm == "全托管")).sum())},
        "drift": drift,
    }


def gap_labels(d):
    return np.select([d <= -2, d <= -0.5, d < 0.5, d < 2], SLICES["ref_gap"][:4], SLICES["ref_gap"][4])


# ---------------------------------------------------------------- 读预测与结果
def load_result(results, tag):
    path = results / (tag + ".json")
    res = json.loads(path.read_text(encoding="utf-8"))
    cells = {(m["seed"], m["scenario"]): m for m in res["results"] if m["val_batch"] == BATCH}
    return res, cells


def load_pred(preds, tag, seed, sc, ids):
    path = preds / ("%s_s%d_%s_%s.csv" % (tag, seed, sc, BATCH))
    p = pd.read_csv(path, dtype={"item_id": str, "decision": str}, float_precision="round_trip")
    p = p.set_index("item_id")
    if not p.index.is_unique or set(p.index) != set(ids):
        raise ValueError("预测商品集合不符：%s" % path.name)
    return p.loc[ids]


# ---------------------------------------------------------------- 单个配置 × 种子
def costs(tier, allow):
    return np.where(allow, [COST_A[t] for t in tier], [COST_R[t] for t in tier])


def cost_at_k(order_idx, tier_w, k):
    allow = np.zeros(len(tier_w), dtype=bool)
    allow[order_idx[:k]] = True
    return costs(tier_w, allow).sum()


def best_k(order_idx, tier_w):
    """按给定顺序依次放行，返回 (最小总代价, 对应放行数)。"""
    ben = np.array([BENEFIT[tier_w[i]] for i in order_idx])
    base = sum(COST_R[t] for t in tier_w)  # 全部驳回
    cum = base - np.r_[0.0, np.cumsum(ben)]
    k = int(np.argmin(cum))
    return float(cum[k]), k


def compare(ctx, ref, cur, kn, ref_margin):
    w = ctx["warm"]
    tier = ctx["tier"]
    a_ref = ref["decision"].values == ALLOW
    a_cur = cur["decision"].values == ALLOW
    if not np.array_equal(ref["score"].values, cur["score"].values):
        raise ValueError("排序分与 ref 不同")
    if not np.array_equal(a_ref[~w], a_cur[~w]):
        raise ValueError("新店商品的决策与 ref 不同")
    c_ref, c_cur = costs(tier, a_ref), costs(tier, a_cur)
    dt = -(c_cur - c_ref) * kn  # 逐商品对综合分的贡献

    # level / order / oracle（只在老店商品上）
    iw = np.flatnonzero(w)
    tier_w = tier[iw]
    ids_w = ctx["ids"][iw].astype(str)  # 同分时按商品编号定序（只用于并列，不是特征）
    g_ref = ref["gap"].values[iw]
    g_cur = cur["gap"].values[iw]
    o_ref = np.lexsort((ids_w, -g_ref))
    o_cur = np.lexsort((ids_w, -g_cur))
    k_ref, k_cur = int(a_ref[iw].sum()), int(a_cur[iw].sum())
    cr, cc = c_ref[iw].sum(), c_cur[iw].sum()
    c_matched = cost_at_k(o_ref, tier_w, k_cur)
    best_ref, kb_ref = best_k(o_ref, tier_w)
    best_cur, kb_cur = best_k(o_cur, tier_w)
    probs = {}
    for name, p in (("ref", ref), ("cur", cur)):
        pw = p[["p_" + t for t in TIERS]].values[iw]
        probs[name] = {t: float(pw[:, j].mean()) for j, t in enumerate(TIERS)}
        probs[name]["pred_benefit_mean"] = float(p["gap"].values[iw].mean())
    cell = {
        "d_total": float(dt.sum()),
        "d_total_warm_only": float(dt[w].sum()),
        "n_warm": int(w.sum()),
        "allow_rate_ref": k_ref / float(len(iw)), "allow_rate": k_cur / float(len(iw)),
        "n_allow_to_reject": int((a_ref & ~a_cur).sum()), "n_reject_to_allow": int((~a_ref & a_cur).sum()),
        "level": float(-(c_matched - cr) * kn), "order": float(-(cc - c_matched) * kn),
        "ref_rank_reproduces_ref": bool(abs(cost_at_k(o_ref, tier_w, k_ref) - cr) < 1e-9),
        "oracle_ref": float(-(best_ref - cr) * kn), "oracle_cur": float(-(best_cur - cr) * kn),
        "oracle_allow_rate_ref": kb_ref / float(len(iw)), "oracle_allow_rate_cur": kb_cur / float(len(iw)),
        "probs_warm": probs,
    }
    cell["oracle_diff"] = cell["oracle_cur"] - cell["oracle_ref"]

    flips = {}
    for t in TIERS:
        m = tier == t
        ar, ra = m & a_ref & ~a_cur, m & ~a_ref & a_cur
        flips[t] = {"n_warm": int((m & w).sum()), "n_allow_to_reject": int(ar.sum()), "n_reject_to_allow": int(ra.sum()),
                    "d_total_allow_to_reject": float(dt[ar].sum()), "d_total_reject_to_allow": float(dt[ra].sum())}

    labels = dict(ctx["labels"])
    labels["ref_gap"] = gap_labels(ref["gap"].values - ref_margin)
    slices = {}
    for s, labs in labels.items():
        names = ctx["cate_groups"] if s == "cate_group" else SLICES[s]
        out = {}
        for b in names:
            m = w & (labs == b)
            nb = int(m.sum())
            out[b] = {"n": nb, "d_total": float(dt[m].sum()),
                      "allow_rate_ref": float(a_ref[m].mean()) if nb else None,
                      "allow_rate": float(a_cur[m].mean()) if nb else None,
                      "n_allow_to_reject": int((m & a_ref & ~a_cur).sum()),
                      "n_reject_to_allow": int((m & ~a_ref & a_cur).sum())}
        slices[s] = out
    return cell, flips, slices, dt


# ---------------------------------------------------------------- 跨种子汇总
def mean_dict(ds):
    out = {}
    for k in ds[0]:
        vals = [d[k] for d in ds]
        if isinstance(vals[0], dict):
            out[k] = mean_dict(vals)
        elif isinstance(vals[0], bool):
            out[k] = all(vals)
        elif all(v is None for v in vals):
            out[k] = None
        else:
            out[k] = float(np.mean([v for v in vals if v is not None]))
    return out


def with_seeds(ds, key="d_total"):
    out = mean_dict(ds)
    vals = [d[key] for d in ds]
    out[key + "_per_seed"] = vals
    out["n_pos"] = int(sum(v > 1e-12 for v in vals))
    out["n_neg"] = int(sum(v < -1e-12 for v in vals))
    return out


def summarize_slices(per_seed_slices):
    out = {}
    for s in per_seed_slices[0]:
        out[s] = {b: with_seeds([ps[s][b] for ps in per_seed_slices]) for b in per_seed_slices[0][s]}
    return out


# ---------------------------------------------------------------- 打印
def f6(x):
    return "—" if x is None else "%+.6f" % x


def pct(x):
    return "—" if x is None else "%.2f%%" % (100 * x)


def print_tables(out):
    for sc in SCENARIOS:
        S = out["scenarios"][sc]
        c = S["counts"]
        print("\n## %s · B05（老店 %d / 全部 %d；填补作用到老店 %d 件，未能填补 %d 件）"
              % (sc, c["n_warm"], c["n_test"], c["n_warm_filled"], c["n_warm_unfilled"]))
        print("\n| 配置 | Δ综合 | 正/负种子 | 老店放行率 ref→配置 | 放行→驳回 | 驳回→放行 | level | order | oracle 差 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cfg in CONFIGS:
            m = S["configs"][cfg]["summary"]
            print("| %s | %s | %d/%d | %s → %s | %.1f | %.1f | %s | %s | %s |" % (
                cfg, f6(m["d_total"]), m["n_pos"], m["n_neg"], pct(m["allow_rate_ref"]), pct(m["allow_rate"]),
                m["n_allow_to_reject"], m["n_reject_to_allow"], f6(m["level"]), f6(m["order"]), f6(m["oracle_diff"])))
        fl = S["configs"]["both_b3"]["flips"]
        print("\n**both_b3 翻转 × 真实档位**（件数与 Δ综合均为五种子均值）\n")
        print("| 档位 | 老店件数 | 放行→驳回 | Δ | 驳回→放行 | Δ |")
        print("|---|---:|---:|---:|---:|---:|")
        for t in TIERS:
            r = fl[t]
            print("| %s | %.0f | %.1f | %s | %.1f | %s |" % (t, r["n_warm"], r["n_allow_to_reject"],
                  f6(r["d_total_allow_to_reject"]), r["n_reject_to_allow"], f6(r["d_total_reject_to_allow"])))
        pw = S["configs"]["both_b3"]["summary"]["probs_warm"]
        dr = S["drift"]
        print("\n**老店概率均值 vs 实际**：ref 预测收益 %+.3f，both 预测收益 %+.3f，实际收益 %+.3f（训练集 %+.3f）"
              % (pw["ref"]["pred_benefit_mean"], pw["cur"]["pred_benefit_mean"],
                 dr["true_benefit_mean"]["warm_test"], dr["true_benefit_mean"]["train_all"]))
        print("\n| | " + " | ".join(TIERS) + " |\n|---|" + "---:|" * len(TIERS))
        for name, d in (("ref 预测", pw["ref"]), ("both 预测", pw["cur"]), ("老店实际", dr["warm_test"]),
                        ("训练集", dr["train_all"])):
            print("| %s | " % name + " | ".join("%.4f" % d[t] for t in TIERS) + " |")
        for s in ("fm_x_price", "shop_last_seen", "ref_gap", "cate_group"):
            print("\n**切片 %s**（both_b3 Δ综合；interaction = both − fill − notext + same）\n" % s)
            print("| 桶 | 件数 | Δ综合 | 正/负 | 放行率 ref→both | interaction | 正/负 |")
            print("|---|---:|---:|---:|---:|---:|---:|")
            sl = S["configs"]["both_b3"]["slices"][s]
            it = S["interaction"]["slices"][s]
            for b, r in sl.items():
                print("| %s | %.0f | %s | %d/%d | %s → %s | %s | %d/%d |" % (
                    b, r["n"], f6(r["d_total"]), r["n_pos"], r["n_neg"], pct(r["allow_rate_ref"]),
                    pct(r["allow_rate"]), f6(it[b]["d_total"]), it[b]["n_pos"], it[b]["n_neg"]))
        it = S["interaction"]["total"]
        print("\n交互项合计 %s（正/负种子 %d/%d）" % (f6(it["d_total"]), it["n_pos"], it["n_neg"]))


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preds-dir", default=str(ROOT / "experiments" / "preds"))
    ap.add_argument("--results-dir", default=str(ROOT / "experiments" / "results"))
    ap.add_argument("--out", default=str(ROOT / "experiments" / "results" / "ITER31_diagnostics.json"))
    ap.add_argument("--skip-iter30-check", action="store_true", help="只用于离线自测")
    a = ap.parse_args()
    preds, results = Path(a.preds_dir), Path(a.results_dir)

    pkg = load_package(str(ROOT))
    tags = ("ref",) + CONFIGS
    res = {c: load_result(results, "ITER31_" + c) for c in tags}
    versions = {c: res[c][0]["versions"] for c in tags}
    if len({json.dumps(v, sort_keys=True) for v in versions.values()}) != 1:
        raise ValueError("各配置的运行环境不一致")
    check = {"preds_match_results": True, "iter30_max_abs_diff": {}, "iter30_match": None}

    out = {"tag": "ITER31_diagnostics", "batch": BATCH, "seeds": list(SEEDS), "configs": list(CONFIGS),
           "git_commit": git_commit(), "versions": lib_versions(), "run_versions": versions["ref"],
           "backend": res["ref"][0]["backend"], "check": check, "scenarios": {}}

    for sc in SCENARIOS:
        ctx = scenario_context(pkg, sc)
        S = {"counts": ctx["counts"], "drift": ctx["drift"], "configs": {}, "warm_margin": {}}
        dts = {c: {} for c in CONFIGS}
        per = {c: {"cells": [], "flips": [], "slices": []} for c in CONFIGS}
        for seed in SEEDS:
            pr = {c: load_pred(preds, "ITER31_" + c, seed, sc, ctx["ids"]) for c in tags}
            met = {}
            for c in tags:
                m = official_metrics(pr[c].reset_index(), ctx["truth"], ctx["test"], ctx["train"])
                cell = res[c][1][(seed, sc)]
                if any(abs(m[k] - cell[k]) > 1e-12 for k in CHECK_KEYS):
                    raise ValueError("预测与结果 JSON 不符：%s seed%d %s" % (c, seed, sc))
                met[c] = m
            floor, best = met["ref"]["floor_loss"], met["ref"]["best_loss"]
            if met["ref"]["dec_score"] <= 0:
                raise ValueError("ref 决策分被截断到 0，逐商品换算不成立")
            kn = 0.4 / (ctx["n"] * (floor - best))
            ref_margin = float(res["ref"][1][(seed, sc)]["run_info"]["margin"])
            for c in CONFIGS:
                cell, flips, slices, dt = compare(ctx, pr["ref"], pr[c], kn, ref_margin)
                diff = met[c]["total"] - met["ref"]["total"]
                if met[c]["dec_score"] <= 0 or abs(cell["d_total"] - diff) > 1e-9:
                    raise ValueError("逐商品贡献之和与综合分差不符：%s seed%d %s（%.3g vs %.3g）"
                                     % (c, seed, sc, cell["d_total"], diff))
                cell["seed"] = seed
                per[c]["cells"].append(cell)
                per[c]["flips"].append(flips)
                per[c]["slices"].append(slices)
                dts[c][seed] = dt
                wd = res[c][1][(seed, sc)]["run_info"].get("warm_decision")
                S["warm_margin"].setdefault(c, []).append(None if wd is None else wd.get("margin"))
            S["warm_margin"].setdefault("ref_main", []).append(ref_margin)

        for c in CONFIGS:
            cells = per[c]["cells"]
            summ = with_seeds([{k: v for k, v in x.items() if k != "seed"} for x in cells])
            S["configs"][c] = {"summary": summ,
                               "per_seed": cells,
                               "flips": mean_dict(per[c]["flips"]),
                               "slices": summarize_slices(per[c]["slices"])}

        # 交互项：both − fill − notext + same（逐商品，再按切片求和）
        labels = dict(ctx["labels"])
        tot, sl_seeds = [], []
        for i, seed in enumerate(SEEDS):
            it = dts["both_b3"][seed] - dts["fill_b3"][seed] - dts["notext_b3"][seed] + dts["same_b3"][seed]
            tot.append({"d_total": float(it.sum())})
            labels["ref_gap"] = gap_labels(load_pred(preds, "ITER31_ref", seed, sc, ctx["ids"])["gap"].values
                                           - S["warm_margin"]["ref_main"][i])
            ss = {}
            for s, labs in labels.items():
                names = ctx["cate_groups"] if s == "cate_group" else SLICES[s]
                ss[s] = {b: {"d_total": float(it[ctx["warm"] & (labs == b)].sum())} for b in names}
            sl_seeds.append(ss)
        S["interaction"] = {"total": with_seeds(tot), "slices": summarize_slices(sl_seeds)}

        # 与 ITER-30 同名配置的 B05 单元逐值对照
        for c, t30 in ITER30.items():
            if a.skip_iter30_check:
                continue
            _, cells30 = load_result(results, t30)
            mx = max(abs(res[c][1][(s, sc)][k] - cells30[(s, sc)][k]) for s in SEEDS for k in CHECK_KEYS)
            key = "%s/%s" % (c, sc)
            check["iter30_max_abs_diff"][key] = mx
        out["scenarios"][sc] = S

    if not a.skip_iter30_check:
        check["iter30_match"] = all(v == 0 for v in check["iter30_max_abs_diff"].values())
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    print("写出 %s；ITER-30 逐值一致：%s" % (a.out, check["iter30_match"]))
    print_tables(out)


if __name__ == "__main__":
    main()
