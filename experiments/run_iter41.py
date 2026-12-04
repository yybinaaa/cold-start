"""Run the fixed ITER-41 matrix through validate.py in single-threaded workers."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, redirect_stdout
from functools import wraps
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from unittest.mock import patch

import validate as val
from audit_iter38 import FOLDS, SEEDS, WEIGHT
from coldstart import features
from run_iter39 import FitCache as StageCache

FIRST = ("ref", "R_st", "S_st", "SD_st", "M_st", "C_st")
SECOND = ("R_s", "R_t", "S_s", "S_t", "M_s", "M_t")
S2S, ST = "shop_knn", "shop_type"
NEIGHBORS = {
    S2S: {"s2s_vec": "mix", "s2s_k": 20, "s2s_output": "mean", "s2s_scope": "all", "knn_mode": "oof"},
    ST: {"st_variant": "hist", "st_key": "k2", "st_min_shops": 3, "st_hist_mode": "cols", "st_scope": "all"},
}
OFFICIAL_VERSIONS = {"python": "3.9.6", "numpy": "1.26.4", "pandas": "2.2.3", "scipy": "1.13.1",
                     "sklearn": "1.5.2", "lightgbm": "4.5.0", "xgboost": "2.1.4"}


def overrides(tag):
    if tag == "ref":
        return {"backend": "lightgbm"}
    route, suffix = tag.split("_")
    groups = [group for key, group in (("s", S2S), ("t", ST)) if key in suffix]
    knobs = {key: value for group in groups for key, value in NEIGHBORS[group].items()}
    main_groups = val.make_config()["feature_groups"]
    all_groups = main_groups + [group for group in groups if group not in main_groups]
    if route == "R":
        opts = dict(knobs, rank_extra_groups=groups, rank_extra_cold_only=True)
    elif route in ("S", "SD"):
        cold = dict(knobs, feature_groups=all_groups, n_bags=3, xgb_bags=0)
        opts = {"cold_score_overrides": cold}
        if route == "SD":
            opts["cold_decision_overrides"] = cold
    else:
        opts = dict(knobs, feature_groups=all_groups)
        if route == "M":
            for group, scope in ((S2S, "s2s_scope"), (ST, "st_scope")):
                if group in groups:
                    opts[scope] = "cold"
    return dict(opts, backend="lightgbm")


class FitCache(StageCache):
    """Share exact intermediate results within one seed and split."""

    def _key(self, name, options):
        cfg = options["cfg"]
        if name == "fit_predict_proba":
            # Match by actual feature matrices, including column order and dtypes.
            options["cfg"] = {key: cfg[key] for key in ("gbdt", "seed", "n_threads", "backend")}
            for key in ("Xtr", "Xte"):
                options[key] = options[key].to_records(index=False)
            return hashlib.sha256(pickle.dumps(options, protocol=4)).digest()
        if name == "fit_bagged":
            cfg = dict(cfg)
            # The enclosing pipeline routes the auxiliary fits before entering fit_bagged.
            for key in ("cold_score_overrides", "cold_decision_overrides", "warm_decision_overrides"):
                cfg.pop(key, None)
            if not options["with_rank"]:
                cfg.update(rank_extra_groups=[], rank_extra_cold_only=False, rank_text_top_values=0)
            if ST not in cfg["feature_groups"] + cfg["rank_extra_groups"]:
                cfg.pop("st_scope", None)
            options["cfg"] = cfg
        return super()._key(name, options)


def run_unit(seed, scenario, fold, tags, scratch, prefix="ITER41_", config_for=overrides,
             cache_type=FitCache, extra_model_stages=()):
    memo = cache_type()
    pkg = val.load_package(val.ROOT)
    results = {}
    abort = scratch / "failed"
    predict_proba = val.pipeline.fit_predict_proba

    @wraps(predict_proba)
    def probabilities(*args, **kwargs):
        p, backend, _ = predict_proba(*args, **kwargs)
        return p, backend, None

    with TemporaryDirectory(dir=scratch) as temp, ExitStack() as stack:
        stack.enter_context(patch.object(val, "load_package", lambda _: pkg))
        stages = [(val.pipeline, "fit_bagged"), (features, "text_probs"), (features, "shop_neighbor_features")]
        stages.extend((val.pipeline, name) for name in extra_model_stages)
        for module, name in stages:
            stack.enter_context(patch.object(module, name, memo.wrap(getattr(module, name))))
        stack.enter_context(patch.object(val.pipeline, "fit_predict_proba", memo.wrap(probabilities)))
        for tag in tags:
            if abort.exists():
                break
            memo.replayed = 0.0
            name = prefix + tag
            argv = ["--tag", name, "--seeds", str(seed), "--scenarios", scenario, "--folds", fold,
                    "--out-dir", temp, "--record-proba-digest", "--record-score-digest"]
            for key, value in config_for(tag).items():
                argv.extend(("--set", key + "=" + json.dumps(value)))
            log = io.StringIO()
            try:
                with redirect_stdout(log):
                    val.main(argv)
                part = json.loads((Path(temp) / (name + ".json")).read_text(encoding="utf-8"))
                if part["backend"] != "lightgbm":
                    raise ValueError("backend=%s" % part["backend"])
            except BaseException as error:
                abort.touch()
                raise RuntimeError("%s seed=%d %s %s\n%s" % (tag, seed, scenario, fold, log.getvalue())) from error
            row = part["results"][0]
            row["cached_seconds"] = row["seconds"]
            row["seconds"] = round(row["seconds"] + memo.replayed, 1)
            results[tag] = part
            print("[done] %s seed=%d %s %s total=%+.6f shared=%.1fs uncached_estimate=%.1fs" %
                  (tag, seed, scenario, fold, row["total"], row["cached_seconds"], row["seconds"]), flush=True)
    return results


def combine(parts):
    first = parts[0]
    for part in parts[1:]:
        for key in ("tag", "backend", "versions", "git_commit", "config"):
            if first[key] != part[key]:
                raise ValueError("%s 的分片 %s 不一致" % (first["tag"], key))
    results = sorted((p["results"][0] for p in parts),
                     key=lambda row: (row["seed"], tuple(WEIGHT).index(row["scenario"]), row["val_batch"]))
    return dict(first, seeds=SEEDS, scenarios=list(WEIGHT), folds=FOLDS, results=results,
                summary=val.summarize_results(results, WEIGHT, SEEDS),
                timing="seconds includes replayed fit times; cached_seconds is measured shared wall time")


def run_matrix(tags, jobs, prefix="ITER41_", config_for=overrides, cache_type=FitCache, extra_model_stages=()):
    root = Path(val.ROOT) / "experiments"
    scratch = root / "preds"
    scratch.mkdir(parents=True, exist_ok=True)
    parts = {tag: [] for tag in tags}
    with TemporaryDirectory(prefix=prefix.lower(), dir=scratch) as temp, ProcessPoolExecutor(max_workers=jobs) as pool:
        units = [pool.submit(run_unit, seed, sc, fold, tags, Path(temp), prefix, config_for,
                             cache_type, extra_model_stages)
                 for seed in SEEDS for sc in WEIGHT for fold in FOLDS]
        try:
            for unit in as_completed(units):
                for tag, part in unit.result().items():
                    parts[tag].append(part)
        except BaseException:
            (Path(temp) / "failed").touch()
            for unit in units:
                unit.cancel()
            raise
    combined = {tag: combine(data) for tag, data in parts.items()}
    for tag, data in combined.items():
        target = root / "results" / (prefix + tag + ".json")
        target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("first", "second"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.jobs <= (os.cpu_count() or 1):
        parser.error("--jobs must be between 1 and the available CPU count")
    if val.lib_versions() != OFFICIAL_VERSIONS:
        parser.error("expected %r; got %r" % (OFFICIAL_VERSIONS, val.lib_versions()))
    run_matrix(FIRST if args.phase == "first" else SECOND, args.jobs)


if __name__ == "__main__":
    main()
