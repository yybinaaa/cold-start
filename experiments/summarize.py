#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把多个 experiments/results/<tag>.json 汇总成对比表（相对基准实验的差值），可直接贴进迭代日志。

若实验与基准都用 --seeds 跑过且种子有交集，额外给出"配对差值"：
  配对Δ = 同一种子下 (实验 combined − 基准 combined) 的均值，σΔ 为其样本标准差，同向 = Δ>0 的种子数 / 种子数。
配对比较消掉了种子本身的好坏，比两次独立结果相减更可靠（日志 §1.3）。

用法：
  python3 experiments/summarize.py --ref ITER01_full_lgbm
  python3 experiments/summarize.py --ref ITER02_ref --glob 'ITER02_*'
"""
import argparse
import fnmatch
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "experiments", "results")


def load(tag):
    with open(os.path.join(RES, tag + ".json"), encoding="utf-8") as f:
        return json.load(f)


def paired(r, ref):
    a = r["summary"].get("combined_by_seed") or {}
    b = ref["summary"].get("combined_by_seed") or {}
    common = sorted(set(a) & set(b), key=int)
    if len(common) < 2:
        return None
    d = np.array([a[s] - b[s] for s in common])
    return d.mean(), d.std(ddof=1), int((d > 0).sum()), len(common)


def hidden_paired(r, ref):
    """hidden 场景（跨折平均）的逐种子配对差均值。"""
    def by_seed(x):
        out = {}
        for s in set(str(q["seed"]) for q in x["results"] if "seed" in q):
            v = [q["total"] for q in x["results"] if str(q.get("seed")) == s and q["scenario"] == "hidden"]
            if v:
                out[s] = float(np.mean(v))
        return out
    a, b = by_seed(r), by_seed(ref)
    common = sorted(set(a) & set(b), key=int)
    if len(common) < 2:
        return None
    return float(np.mean([a[s] - b[s] for s in common]))


SCEN_W = {"public": 0.3, "hidden": 0.7}


def metric_by_seed(x, metric):
    """{seed: Σ_场景 权重 × 跨折均值(metric)}，权重 0.3/0.7 与 combined 一致；缺值（None）跳过。"""
    out = {}
    for s in sorted(set(str(q.get("seed")) for q in x["results"])):
        tot, ok = 0.0, True
        for sc, w in SCEN_W.items():
            v = [q[metric] for q in x["results"] if str(q.get("seed")) == s and q["scenario"] == sc
                 and q.get(metric) is not None]
            if not v:
                ok = False
                break
            tot += w * float(np.mean(v))
        if ok:
            out[s] = tot
    return out


def metric_table(tags, ref, metrics):
    """ITER-08：对任意单项指标做配对多种子比较（如 ndcg_cold / dec_sub_cold / auc_sa_cold）。"""
    for metric in metrics:
        b = metric_by_seed(ref, metric)
        if not b:
            print("\n基准里没有指标 %s（结果文件可能早于 ITER-08）" % metric)
            continue
        print("\n#### %s（0.3×public + 0.7×hidden，跨折均值；配对Δ 相对基准）" % metric)
        print("| 实验 | 值 | 配对Δ ± σΔ | 同向 |")
        print("|---|---:|---|---:|")
        for t in tags:
            a = metric_by_seed(load(t), metric)
            common = sorted(set(a) & set(b), key=int)
            if not common:
                continue
            d = np.array([a[s] - b[s] for s in common])
            sd = d.std(ddof=1) if len(d) > 1 else 0.0
            print("| %s | %.4f | %+.4f ± %.4f | %d/%d |" % (
                t, float(np.mean([a[s] for s in common])), d.mean(), sd, int((d > 0).sum()), len(d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--glob", default="*")
    ap.add_argument("--metrics", default="", help="额外的单项指标配对表，逗号分隔，如 ndcg_cold,dec_sub_cold,auc_sa_cold")
    a = ap.parse_args()
    ref = load(a.ref)
    rs = ref["summary"]
    tags = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(RES, "*.json")))
    tags = [t for t in tags if fnmatch.fnmatch(t, a.glob)]
    print("| 实验 | backend | 种子数 | combined | Δcombined | 配对Δ ± σΔ | 同向 | hidden 配对Δ | public | hidden "
          "| hidden 决策增量 | hidden 冷启动 |")
    print("|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|")
    for t in tags:
        r = load(t)
        s = r["summary"]
        if "combined_total" not in s:
            continue
        p = paired(r, ref)
        hp = hidden_paired(r, ref)
        pstr, same = ("%+.4f ± %.4f" % (p[0], p[1]), "%d/%d" % (p[2], p[3])) if p else ("–", "–")
        print("| %s | %s | %d | %+.4f | %+.4f | %s | %s | %s | %+.4f | %+.4f | %+.4f | %+.4f |" % (
            t, r.get("backend") or r.get("method"), len(r.get("seeds") or [1]), s["combined_total"],
            s["combined_total"] - rs["combined_total"], pstr, same, "%+.4f" % hp if hp is not None else "–",
            s["public"]["total"], s["hidden"]["total"], s["hidden"]["dec_score"], s["hidden"]["ndcg_cold"]))
    metrics = [m.strip() for m in a.metrics.split(",") if m.strip()]
    if metrics:
        metric_table([t for t in tags if "combined_total" in load(t)["summary"]], ref, metrics)


if __name__ == "__main__":
    main()
