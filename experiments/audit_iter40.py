"""Check ITER-40 isolation, paired scores, and prior/decision diagnostics."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_iter38 import FLOOR, METRICS, SCORE_KEYS, WEIGHT, combined
from run_iter40 import FIRST, FOLDS, SECOND, SEEDS

TIMING = {"seconds", "cached_seconds"}
REQUIRED = {(seed, sc, fold) for seed in SEEDS for sc in WEIGHT for fold in FOLDS}
DECISION_ONLY = ("ls_global", "ls_half", "ls_seg", "ls_train", "cs_bin", "cs_reg", "cs_reg_cold", "cs_reg_nested")
RANK_ONLY = ("ord_score", "reg_score")


def load(results_dir, tag):
    path = results_dir / (tag + ".json")
    if not path.is_file():
        raise ValueError("[缺失] %s" % path)
    data = json.loads(path.read_text(encoding="utf-8"))
    units = {(v["seed"], v["scenario"], v["val_batch"]): v for v in data["results"]}
    if data["backend"] != "lightgbm" or set(units) != REQUIRED or len(data["results"]) != len(REQUIRED):
        raise ValueError("%s 需要 LightGBM 的 20 个完整、唯一的单元" % tag)
    return units


def check(ref, previous, candidates):
    failures = []
    for unit, row in ref.items():
        earlier = previous[unit]
        for key in sorted((row.keys() | earlier.keys()) - TIMING - {"run_info"}):
            if row.get(key) != earlier.get(key):
                failures.append("ref vs ITER38_ref %s %s: %r != %r" % (unit, key, row.get(key), earlier.get(key)))
    for tag, values in candidates.items():
        for unit, row in values.items():
            base = ref[unit]
            dec_keys = [key for key in base if key.startswith(("dec_", "allow_rate", "avg_loss"))]
            checks = []
            if tag in DECISION_ONLY:
                checks.append(("ref", base, SCORE_KEYS))
            if tag in RANK_ONLY:
                checks.append(("ref", base, dec_keys))
                for key in ("calibration", "margin", "nested_batches", "margin_stats", "warm_decision"):
                    if row["run_info"].get(key) != base["run_info"].get(key):
                        failures.append("%s vs ref %s run_info.%s" % (tag, unit, key))
            if tag == "ls_ord":
                checks.append(("ord_score", candidates["ord_score"][unit], SCORE_KEYS))
                checks.append(("ls_global", candidates["ls_global"][unit], dec_keys))
            for target, other, keys in checks:
                for key in keys:
                    if key not in row or key not in other or row[key] != other[key]:
                        failures.append("%s vs %s %s %s: %r != %r" % (tag, target, unit, key, row.get(key), other.get(key)))
            if tag.startswith("ls_"):
                diagnostics = row["run_info"].get("label_shift", {})
                if any(not 0.0 <= diagnostics.get(key, float("nan")) <= 2.0 + 1e-9
                       for key in ("source_l1", "target_l1")):
                    failures.append("%s %s 缺少有效的先验偏移 L1 诊断" % (tag, unit))
    return failures


def get_pairing(values, ref):
    d = combined(values) - combined(ref)
    sd = d.std(ddof=1)
    threshold = max(2 * sd / np.sqrt(len(SEEDS)), FLOOR)
    hidden = np.mean([v["total"] - ref[u]["total"] for u, v in values.items() if u[1] == "hidden"])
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
            tag, combined(data).mean(), *get_pairing(data, ref)))

    print("\n| 配置 | public B04 Δ | public B05 Δ | hidden B04 Δ | hidden B05 Δ |\n|---|---:|---:|---:|---:|")
    for tag, data in candidates.items():
        diffs = [np.mean([data[(s, sc, f)]["total"] - ref[(s, sc, f)]["total"] for s in SEEDS])
                 for sc in WEIGHT for f in FOLDS]
        print("| %s | %+.6f | %+.6f | %+.6f | %+.6f |" % (tag, *diffs))

    print("\n| 配置 | " + " | ".join(METRICS) + " |\n|---|" + "---:|" * len(METRICS))
    for tag, data in candidates.items():
        diffs = [combined(data, key) - combined(ref, key) for key in METRICS]
        print("| %s | %s |" % (tag, " | ".join("%+.6f (%d/5)" % (d.mean(), (d > 0).sum()) for d in diffs)))

    print("\n| 配置 | public 秒（独立估算／共享实测） | hidden 秒（独立估算／共享实测） |\n|---|---:|---:|")
    for tag, data in {"ref": ref, **candidates}.items():
        by_scene = [[v for u, v in data.items() if u[1] == sc] for sc in WEIGHT]
        print("| %s | %s |" % (tag, " | ".join("%.1f / %.1f" % (
            np.mean([v["seconds"] for v in rows]), np.mean([v.get("cached_seconds", v["seconds"]) for v in rows]))
            for rows in by_scene)))

    print("\n| 先验偏移 | 估计先验 L1 | 源先验 L1 |\n|---|---:|---:|")
    for tag, data in candidates.items():
        if tag.startswith("ls_"):
            details = [v["run_info"]["label_shift"] for v in data.values()]
            print("| %s | %.6f | %.6f |" % (tag, np.mean([d["target_l1"] for d in details]),
                                             np.mean([d["source_l1"] for d in details])))

    print("\n| 直接决策 | public 放行率 Δ | hidden 放行率 Δ |\n|---|---:|---:|")
    for tag, data in candidates.items():
        if tag.startswith("cs_"):
            diffs = [np.mean([v["allow_rate"] - ref[u]["allow_rate"] for u, v in data.items() if u[1] == sc])
                     for sc in WEIGHT]
            print("| %s | %+.6f | %+.6f |" % (tag, *diffs))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=("first", "all"), default="all")
    ap.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = ap.parse_args()
    try:
        ref = load(args.results_dir, "ITER40_ref")
        previous = load(args.results_dir, "ITER38_ref")
        tags = FIRST[1:] if args.phase == "first" else FIRST[1:] + SECOND
        candidates = {tag: load(args.results_dir, "ITER40_" + tag) for tag in tags}
        bad = check(ref, previous, candidates)
    except (ValueError, KeyError, TypeError) as error:
        raise SystemExit("[FAIL] 需要 Claude 复核：%s" % error) from error
    if bad:
        raise SystemExit("[FAIL] 需要 Claude 复核，共 %d 处：\n%s" % (len(bad), "\n".join(bad)))
    print("[OK] ref 逐值复现 ITER38_ref，排序与放行开关隔离，ls_ord 的两条链路逐值复现各自单项。")
    print_tables(ref, candidates)


if __name__ == "__main__":
    main()
