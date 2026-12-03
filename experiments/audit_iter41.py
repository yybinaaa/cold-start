"""Audit the ITER-41 routes and apply the prespecified five-seed adoption rule."""
import argparse
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from audit_iter39 import REQUIRED, TIMING, load, pairing, print_tables
from run_iter41 import FIRST, SECOND

MISSING = object()
PROBA = "proba_sha256"
WARM_SCORE = "warm_score_sha256"


def compare(errors, label, actual, expected, keys, prefix=""):
    for key in sorted(keys):
        if actual.get(key, MISSING) != expected.get(key, MISSING):
            errors.append("%s %s%s: %r != %r" % (label, prefix, key, actual.get(key, "<缺失>"),
                                                  expected.get(key, "<缺失>")))


def check(ref, previous, candidates):
    errors = []
    for unit, row in ref.items():
        base = previous[unit]
        fields = (row.keys() | base.keys()) - TIMING - {"run_info"}
        compare(errors, "ref vs ITER38_ref %s" % (unit,), row, base, fields)

    for tag, data in {"ref": ref, **candidates}.items():
        for unit, row in data.items():
            base = ref[unit]
            info, ref_info = row["run_info"], base["run_info"]
            label = "%s %s" % (tag, unit)
            for digest in (PROBA, WARM_SCORE):
                if not re.fullmatch(r"[0-9a-f]{64}", str(info.get(digest))):
                    errors.append("%s run_info.%s 缺少有效 SHA-256" % (label, digest))
            if unit[1] == "hidden":
                if not isinstance(info.get("warm_decision"), dict):
                    errors.append("%s run_info.warm_decision 缺失" % label)
                compare(errors, label, info, ref_info, ("warm_decision",), prefix="run_info.")

            if tag.startswith(("R_", "S_")):
                decision = [k for k in row.keys() | base.keys() if k.startswith(("dec_", "allow_rate", "avg_loss"))]
                compare(errors, label, row, base, decision)
                compare(errors, label, info, ref_info, (PROBA,), prefix="run_info.")
            if tag.startswith("R_"):
                compare(errors, label, info, ref_info,
                        ("calibration", "margin", "nested_batches", "margin_stats"), prefix="run_info.")
            if tag.startswith("S_"):
                compare(errors, label, info, ref_info, (WARM_SCORE,), prefix="run_info.")
            if tag == "SD_st":
                score_row = candidates["S_st"][unit]
                ranking = [k for k in row.keys() | score_row.keys() if k.startswith(("ndcg_", "auc_"))]
                compare(errors, label + " vs S_st", row, score_row, ranking + ["per_group"])
    return errors


def select_candidate(ref, candidates):
    paired = {tag: pairing(data, ref) for tag, data in candidates.items()}
    passing = {tag: result[0] for tag, result in paired.items() if result[-1] == "有效"}
    if not passing:
        return None
    best = max(passing.values())
    eligible = [tag for tag, delta in passing.items() if best - delta < 0.001]
    extra_models = {"R": 0, "M": 0, "C": 0, "S": 1, "SD": 2}
    return min(eligible, key=lambda tag: (extra_models[tag.split("_")[0]], tag.endswith("_st"), -passing[tag]))


def report(root, phase):
    try:
        ref = load(root, "ITER41_ref")
        previous = load(root, "ITER38_ref")
        names = FIRST[1:] if phase == "first" else FIRST[1:] + SECOND
        candidates = {tag: load(root, "ITER41_" + tag) for tag in names}
        errors = check(ref, previous, candidates)
    except (ValueError, KeyError, TypeError) as error:
        raise SystemExit("[FAIL] 需要 Claude 复核：%s" % error) from error
    if errors:
        raise SystemExit("[FAIL] 需要 Claude 复核，共 %d 处：\n%s" % (len(errors), "\n".join(errors)))
    print("[OK] ref 复现 ITER38_ref，R 的概率与决策、S 的概率和决策及老店分数、"
          "SD 与 S 的排序指标、hidden 的老店决策分支全部逐值一致。")
    print_tables(ref, candidates)
    tag = select_candidate(ref, candidates)
    if phase == "all":
        print("\n待做部署核验的候选：%s" % tag if tag else "\n无有效配置，保留 v1.2 默认。")


def self_test():
    sample = dict(total=0.3, dec_score=0.1, dec_sub_warm=0.12, dec_sub_cold=0.09, allow_rate=0.6,
                  avg_loss_warm=0.4, ndcg_strat=0.4, ndcg_cold=0.5, auc_sa_cold=0.8, per_group={},
                  seconds=1.0, cached_seconds=0.5, run_info=dict(
                      proba_sha256="a" * 64, warm_score_sha256="b" * 64,
                      warm_decision={"applied": True}, calibration={"mode": "vector"}, margin=0.0))
    rows = [dict(sample, seed=s, scenario=sc, val_batch=f) for s, sc, f in sorted(REQUIRED)]

    def write(root, name, results):
        (root / (name + ".json")).write_text(json.dumps(dict(backend="lightgbm", results=results)), encoding="utf-8")

    with TemporaryDirectory() as temp:
        root = Path(temp)
        write(root, "ITER38_ref", rows)
        for tag in FIRST + SECOND:
            write(root, "ITER41_" + tag, rows)
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            report(root, "all")
        if not stdout.getvalue().startswith("[OK]"):
            raise SystemExit("[FAIL] 需要 Claude 复核：审计替身文件未得到 [OK]")
        cases = (
            ("ref", "total", 0.0),
            ("R_s", "dec_score", 0.0),
            ("R_t", "run_info." + PROBA, "c" * 64),
            ("R_st", "run_info.margin", 1.0),
            ("S_s", "run_info." + PROBA, "c" * 64),
            ("S_t", "run_info." + WARM_SCORE, "c" * 64),
            ("SD_st", "ndcg_strat", 0.0),
            ("C_st", "run_info.warm_decision", {"applied": False}),
        )
        for tag, field, value in cases:
            changed = copy.deepcopy(rows)
            row = next(r for r in changed if r["scenario"] == "hidden")
            if field.startswith("run_info."):
                row["run_info"][field.split(".", 1)[1]] = value
            else:
                row[field] = value
            name = "ITER41_" + tag
            write(root, name, changed)
            try:
                report(root, "all")
            except SystemExit as error:
                if not str(error).startswith("[FAIL]") or field not in str(error):
                    raise
            else:
                raise SystemExit("[FAIL] 需要 Claude 复核：替身文件的 %s %s 改动未被检出" % (tag, field))
            write(root, name, rows)
    print("[OK] 替身文件通过；八处独立修改均触发预期的 [FAIL]。")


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
