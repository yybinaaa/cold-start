"""Verify ITER-39 route isolation and report paired five-seed results."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_iter38 import FLOOR, FOLDS, METRICS, SEEDS, WEIGHT, combined
from run_iter39 import FIRST, SECOND

REQUIRED = {(seed, sc, fold) for seed in SEEDS for sc in WEIGHT for fold in FOLDS}
TIMING = {"seconds", "cached_seconds"}


def load(root, tag):
    path = root / (tag + ".json")
    if not path.is_file():
        raise ValueError("[缺失] %s" % path)
    data = json.loads(path.read_text(encoding="utf-8"))
    units = {(v["seed"], v["scenario"], v["val_batch"]): v for v in data["results"]}
    if data["backend"] != "lightgbm" or set(units) != REQUIRED or len(data["results"]) != len(REQUIRED):
        raise ValueError("%s 需要 LightGBM 的 20 个完整、唯一的单元" % tag)
    return units


def check(ref, previous, candidates):
    bad = []
    for unit, row in ref.items():
        base = previous[unit]
        keys = (row.keys() | base.keys()) - TIMING - {"run_info"}
        for key in sorted(keys):
            if row.get(key) != base.get(key):
                bad.append("ref vs ITER38_ref %s %s: %r != %r" % (unit, key, row.get(key), base.get(key)))
    for tag, data in candidates.items():
        for unit, row in data.items():
            base = ref[unit]
            info, ref_info = row["run_info"], base["run_info"]
            if unit[1] == "hidden" and ("warm_decision" not in info or info["warm_decision"] != ref_info["warm_decision"]):
                bad.append("%s %s 老店决策模型的校准、阈值或商品数与 ref 不同" % (tag, unit))
            if tag != "s2s_mix_rank":
                continue
            fields = [k for k in base if k.startswith(("dec_", "allow_rate", "avg_loss"))]
            fields += ["dec_score", "dec_raw"]
            for key in sorted(set(fields)):
                if key not in row or row[key] != base[key]:
                    bad.append("%s %s %s: %r != %r" % (tag, unit, key, row.get(key), base[key]))
            for key in ("calibration", "margin", "nested_batches", "margin_stats", "proba_sha256"):
                if info.get(key) != ref_info.get(key) or (key == "proba_sha256" and not info.get(key)):
                    bad.append("%s %s run_info.%s 与 ref 不同" % (tag, unit, key))
    return bad


def pairing(data, ref):
    d = combined(data) - combined(ref)
    sd = d.std(ddof=1)
    threshold = max(2 * sd / np.sqrt(len(SEEDS)), FLOOR)
    hidden = np.mean([v["total"] - ref[u]["total"] for u, v in data.items() if u[1] == "hidden"])
    if d.mean() >= threshold and (d > 0).all() and hidden >= 0:
        verdict = "有效"
    elif d.mean() <= -threshold and (d < 0).all() and hidden <= 0:
        verdict = "有害"
    else:
        verdict = "持平"
    return d.mean(), sd, threshold, int((d > 0).sum()), hidden, verdict


def print_tables(ref, candidates):
    print("\n| 配置 | 综合分 | 配对 Δ ± σ | 门槛 | 正向种子 | hidden Δ | 判定 |")
    print("|---|---:|---:|---:|---:|---:|---|")
    print("| ref | %.6f | 基准 | — | — | — | — |" % combined(ref).mean())
    for tag, data in candidates.items():
        print("| %s | %.6f | %+.6f ± %.6f | %.6f | %d/5 | %+.6f | %s |" % (
            tag, combined(data).mean(), *pairing(data, ref)))

    print("\n| 配置 | public B04 Δ | public B05 Δ | hidden B04 Δ | hidden B05 Δ |\n|---|---:|---:|---:|---:|")
    for tag, data in candidates.items():
        d = [np.mean([data[(s, sc, f)]["total"] - ref[(s, sc, f)]["total"] for s in SEEDS])
             for sc in WEIGHT for f in FOLDS]
        print("| %s | %+.6f | %+.6f | %+.6f | %+.6f |" % (tag, *d))

    print("\n| 配置 | " + " | ".join(METRICS) + " |\n|---|" + "---:|" * len(METRICS))
    for tag, data in candidates.items():
        d = [combined(data, key) - combined(ref, key) for key in METRICS]
        print("| %s | %s |" % (tag, " | ".join("%+.6f (%d/5)" % (x.mean(), (x > 0).sum()) for x in d)))

    print("\n| 配置 | public 秒（独立估算／共享实测） | hidden 秒（独立估算／共享实测） |\n|---|---:|---:|")
    for tag, data in {"ref": ref, **candidates}.items():
        by_scene = [[v for u, v in data.items() if u[1] == sc] for sc in WEIGHT]
        print("| %s | %s |" % (tag, " | ".join("%.1f / %.1f" % (
            np.mean([v["seconds"] for v in rows]), np.mean([v.get("cached_seconds", v["seconds"]) for v in rows]))
            for rows in by_scene)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("first", "all"), default="all")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    try:
        ref = load(args.results_dir, "ITER39_ref")
        previous = load(args.results_dir, "ITER38_ref")
        names = FIRST[1:] if args.phase == "first" else FIRST[1:] + SECOND
        candidates = {tag: load(args.results_dir, "ITER39_" + tag) for tag in names}
        bad = check(ref, previous, candidates)
    except (ValueError, KeyError, TypeError) as error:
        raise SystemExit("[FAIL] 需要 Claude 复核：%s" % error) from error
    if bad:
        raise SystemExit("[FAIL] 需要 Claude 复核，共 %d 处：\n%s" % (len(bad), "\n".join(bad)))
    print("[OK] ref 逐值复现 ITER38_ref，老店专用模型一致，排序专用配置的决策与五档概率逐值一致。")
    print_tables(ref, candidates)


if __name__ == "__main__":
    main()
