#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把多个 experiments/results/<tag>.json 汇总成对比表（相对基准实验的差值），可直接贴进迭代日志。

用法：
  python3 experiments/summarize.py --ref ITER00_full                 # 全部结果对比 ITER00_full
  python3 experiments/summarize.py --ref ITER00_full --glob 'ITER01_*'
"""
import argparse
import fnmatch
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "experiments", "results")


def load(tag):
    with open(os.path.join(RES, tag + ".json"), encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--glob", default="*")
    a = ap.parse_args()
    ref = load(a.ref)["summary"]
    tags = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(RES, "*.json")))
    tags = [t for t in tags if fnmatch.fnmatch(t, a.glob)]
    print("| 实验 | backend | combined | Δcombined | public | hidden | hidden 决策增量 | hidden 冷启动 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for t in tags:
        r = load(t)
        s = r["summary"]
        if "combined_total" not in s:
            continue
        print("| %s | %s | %+.4f | %+.4f | %+.4f | %+.4f | %+.4f | %+.4f |" % (
            t, r.get("backend") or r.get("method"), s["combined_total"],
            s["combined_total"] - ref["combined_total"], s["public"]["total"], s["hidden"]["total"],
            s["hidden"]["dec_score"], s["hidden"]["ndcg_cold"]))


if __name__ == "__main__":
    main()
