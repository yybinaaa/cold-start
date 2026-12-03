"""Audit the ITER-42 routes and report paired five-seed adoption results."""
import argparse
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from audit_iter38 import FOLDS, SEEDS, WEIGHT
from audit_iter39 import REQUIRED, TIMING, load, pairing, print_tables
from audit_iter41 import PROBA, WARM_SCORE, compare
from run_iter42 import FIRST, SECOND

TRAIN_COLD = "n_train_cold"
SCORE_ONLY = ("FT_s", "SEP_s")
DECISION_SPECIALISTS = ("FT_sd", "FT_sd_warm", "SEP_sd")
SAME_RANKING = {"FT_sd": "FT_s", "SEP_sd": "SEP_s"}


def ranking_fields(row, base):
    return [k for k in row.keys() | base.keys() if k.startswith(("ndcg_", "auc_"))] + ["per_group"]


def check(ref, previous, candidates):
    errors = []
    for unit, row in ref.items():
        base = previous[unit]
        keys = (row.keys() | base.keys()) - TIMING - {"run_info"}
        compare(errors, "ref vs ITER38_ref %s" % (unit,), row, base, keys)
    for tag, data in {"ref": ref, **candidates}.items():
        for unit, row in data.items():
            ref_row = ref[unit]
            info, ref_info = row["run_info"], ref_row["run_info"]
            label = "%s %s" % (tag, unit)
            for digest in (PROBA, WARM_SCORE):
                if not re.fullmatch(r"[0-9a-f]{64}", str(info.get(digest))):
                    errors.append("%s run_info.%s 缺少有效 SHA-256" % (label, digest))
            if type(info.get(TRAIN_COLD)) is not int or info[TRAIN_COLD] < 1:
                errors.append("%s run_info.%s 缺少正整数" % (label, TRAIN_COLD))
            compare(errors, label, info, ref_info, (TRAIN_COLD,), prefix="run_info.")
            if unit[1] == "hidden":
                if not isinstance(info.get("warm_decision"), dict):
                    errors.append("%s run_info.warm_decision 缺失" % label)
                compare(errors, label, info, ref_info, ("warm_decision",), prefix="run_info.")
            if tag == "ref":
                continue
            if not tag.startswith("W"):
                compare(errors, label, info, ref_info, (WARM_SCORE,), prefix="run_info.")
            if tag.startswith("CAL_"):
                compare(errors, label, row, ref_row, ranking_fields(row, ref_row))
            if tag in SCORE_ONLY:
                fields = [k for k in row.keys() | ref_row.keys() if k.startswith(("dec_", "allow_rate", "avg_loss"))]
                compare(errors, label, row, ref_row, fields)
                compare(errors, label, info, ref_info, (PROBA,), prefix="run_info.")
            if tag in DECISION_SPECIALISTS:
                info_cold = info.get("cold_decision", {})
                # B02 的嵌套训练窗只有观测起点 B01，无法训练 SEP 或续训 FT。
                usable = [b for b in ref_info["nested_batches"] if b != "B02"]
                compare(errors, label, info_cold, {"nested_batches": usable},
                        ("nested_batches",), prefix="run_info.cold_decision.")
                if not usable:
                    compare(errors, label, info_cold, {"calibration": None},
                            ("calibration",), prefix="run_info.cold_decision.")
            other = SAME_RANKING.get(tag)
            if other in candidates:
                score_row = candidates[other][unit]
                compare(errors, label + " vs " + other, row, score_row, ranking_fields(row, score_row))
    return errors


def select_candidate(ref, candidates):
    paired = {tag: pairing(data, ref) for tag, data in candidates.items()}
    qualifying = {tag: result[0] for tag, result in paired.items() if result[-1] == "有效"}
    if not qualifying:
        return None
    best = max(qualifying.values())
    eligible = [tag for tag, delta in qualifying.items() if best - delta < 0.001]
    order = {"CAL": 0, "W2": 1, "W3": 1, "FT": 2, "SEP": 3}
    return min(eligible, key=lambda tag: (order[tag.split("_")[0]], tag in DECISION_SPECIALISTS, -qualifying[tag]))


def print_counts(ref):
    print("\n| 种子 | " + " | ".join("%s %s 新店训练数" % (sc, fold) for sc in WEIGHT for fold in FOLDS) + " |")
    print("|---:|---:|---:|---:|---:|")
    for seed in SEEDS:
        counts = [ref[(seed, sc, f)]["run_info"][TRAIN_COLD] for sc in WEIGHT for f in FOLDS]
        print("| %d | %d | %d | %d | %d |" % (seed, *counts))


def report(root, phase):
    try:
        ref = load(root, "ITER42_ref")
        previous = load(root, "ITER38_ref")
        tags = FIRST[1:] if phase == "first" else FIRST[1:] + SECOND
        candidates = {tag: load(root, "ITER42_" + tag) for tag in tags}
        errors = check(ref, previous, candidates)
    except (ValueError, KeyError, TypeError) as error:
        raise SystemExit("[FAIL] 需要 Claude 复核：%s" % error) from error
    if errors:
        raise SystemExit("[FAIL] 需要 Claude 复核，共 %d 处：\n%s" % (len(errors), "\n".join(errors)))
    suffix = "SEP_s 与 SEP_sd 在第二批汇总时核对。" if phase == "first" else "两组只排序/联合路线的排序逐值一致。"
    print("[OK] 基准逐值复现 ITER38_ref，CAL 排序、只排序路线的决策与概率、"
          "除 W 外的老店分数、全部 hidden 老店分支与训练样本计数均通过核对。" + suffix)
    print_tables(ref, candidates)
    print_counts(ref)
    if phase == "all":
        tag = select_candidate(ref, candidates)
        print("\n待做部署核验的候选：%s" % tag if tag else "\n无有效配置，保留 v1.2 默认。")


def self_test():
    sample = dict(total=0.3, dec_score=0.1, dec_sub_warm=0.12, dec_sub_cold=0.09, allow_rate=0.6,
                  avg_loss_warm=0.4, ndcg_strat=0.4, ndcg_cold=0.5, auc_sa_cold=0.8, per_group={},
                  seconds=1., cached_seconds=0.5, run_info=dict(
                      proba_sha256="a" * 64, warm_score_sha256="b" * 64, n_train_cold=2207,
                      warm_decision={"applied": True}, calibration={"mode": "vector"}, margin=0.,
                      nested_batches=["B02", "B03"]))
    rows = [dict(copy.deepcopy(sample), seed=seed, scenario=sc, val_batch=fold) for seed, sc, fold in sorted(REQUIRED)]
    data = {tag: copy.deepcopy(rows) for tag in FIRST + SECOND}
    for tag in DECISION_SPECIALISTS:
        for row in data[tag]:
            row["run_info"]["cold_decision"] = {"nested_batches": ["B03"], "calibration": {"mode": "vector"}}

    def write(root, name, results):
        (root / (name + ".json")).write_text(json.dumps(dict(backend="lightgbm", results=results)), encoding="utf-8")

    with TemporaryDirectory() as temp:
        root = Path(temp)
        write(root, "ITER38_ref", rows)
        for tag, results in data.items():
            write(root, "ITER42_" + tag, results)
        for phase in ("first", "all"):
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                report(root, phase)
            if not stdout.getvalue().startswith("[OK]"):
                raise SystemExit("[FAIL] 需要 Claude 复核：替身结果的 %s 审计未得到 [OK]" % phase)
        cases = (
            ("ref", "total", 0.0),
            ("CAL_c", "ndcg_cold", 0.0),
            ("FT_s", "run_info." + PROBA, "c" * 64),
            ("SEP_s", "dec_score", 0.),
            ("FT_sd", "run_info." + WARM_SCORE, "d" * 64),
            ("SEP_sd", "auc_sa_cold", 0.0),
            ("W3", "run_info.warm_decision", {"applied": False}),
            ("FT_sd_warm", "run_info.cold_decision.nested_batches", ["B02", "B03"]),
            ("CAL_cf", "run_info." + TRAIN_COLD, 100),
        )
        for tag, field, changed in cases:
            results = copy.deepcopy(data[tag])
            row = next(r for r in results if r["scenario"] == "hidden")
            keys = field.split(".")
            for key in keys[:-1]:
                row = row[key]
            row[keys[-1]] = changed
            name = "ITER42_" + tag
            write(root, name, results)
            try:
                report(root, "all")
            except SystemExit as error:
                if not str(error).startswith("[FAIL]") or field not in str(error):
                    raise
            else:
                raise SystemExit("[FAIL] 需要 Claude 复核：替身结果的 %s %s 改动未被检出" % (tag, field))
            write(root, name, data[tag])
    print("[OK] 两批替身结果通过；九处独立修改均触发预期的 [FAIL]。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("first", "all"), default="all")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        report(args.results_dir, args.phase)


if __name__ == "__main__":
    main()
