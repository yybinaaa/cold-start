"""Run ITER-40 in the official validation splits, sharing identical fits within each unit."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import datetime
import inspect
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import validate as val

SEEDS = (1, 2, 3, 4, 5)
FOLDS = ("B04", "B05")
SCENARIOS = tuple(val.SCENARIO_WEIGHT)
FIRST = ("ref", "ls_global", "ls_seg", "ord_score", "cs_reg", "cs_bin", "ls_ord")
SECOND = ("ls_half", "ls_train", "ls_score", "ord_dec", "reg_score", "cs_reg_cold", "cs_reg_nested")
GLOBAL = {"label_shift.mode": "global"}
ORD = {"ord_bags": 3}
CS_REG = {"cs_decision.mode": "reg"}
OPTIONS = {
    "ref": {},
    "ls_global": GLOBAL,
    "ls_half": {**GLOBAL, "label_shift.shrink": 0.5},
    "ls_seg": {"label_shift.mode": "segment"},
    "ls_train": {**GLOBAL, "label_shift.source_prior": "train"},
    "ls_score": {**GLOBAL, "label_shift.apply_to_score": True},
    "ord_score": ORD,
    "ord_dec": {**ORD, "ord_dec": True},
    "reg_score": {"reg_score_weight": 0.25},
    "cs_bin": {"cs_decision.mode": "binary"},
    "cs_reg": CS_REG,
    "cs_reg_cold": {**CS_REG, "cs_decision.scope": "cold"},
    "cs_reg_nested": {**CS_REG, "cs_decision.threshold": "nested"},
    "ls_ord": {**GLOBAL, **ORD},
}
NEW_OPTIONS = {key.split(".")[0] for opts in OPTIONS.values() for key in opts}


def overrides(tag):
    return dict(OPTIONS[tag], backend="lightgbm")


class FitCache:
    """Cache stages for one split and seed. Configuration, row sets and cutoff must match."""

    def __init__(self):
        self.replayed = 0.0

    def wrap(self, fn):
        signature = inspect.signature(fn)
        cache = {}

        def call(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            options = dict(bound.arguments)
            train, test, aux, cfg = (options.pop(k) for k in ("train", "test", "aux", "cfg"))
            fit = options.pop("fit", None)
            # These switches act after feature construction and the base model fits.
            unchanged = {k: v for k, v in cfg.items() if k not in NEW_OPTIONS}
            if fit is val.pipeline.fit_predict_cost:
                options["cost_mode"] = cfg["cs_decision"]["mode"]
            # Auxiliary histories always come from the same package and only vary by cutoff in this worker.
            key = (tuple(train["item_id"]), tuple(test["item_id"]), len(aux["shop_hist"]), len(aux["cat_trend"]),
                   fit, json.dumps(unchanged, sort_keys=True), tuple(options.items()))
            if key in cache:
                predictions, elapsed = cache[key]
                self.replayed += elapsed
                return predictions
            started, replayed = time.perf_counter(), self.replayed
            predictions = fn(*args, **kwargs)
            cache[key] = (predictions, time.perf_counter() - started + self.replayed - replayed)
            return predictions

        return call


def run_unit(seed, scenario, batch, tags):
    pkg = val.load_package(val.ROOT)
    memo = FitCache()
    results = {}
    print("[start] seed=%d %s %s" % (seed, scenario, batch), flush=True)
    with ExitStack() as stack:
        for name in ("fit_bagged", "_fit_auxiliary", "build_features"):
            stack.enter_context(patch.object(val.pipeline, name, memo.wrap(getattr(val.pipeline, name))))
        for tag in tags:
            memo.replayed = 0.0
            cfg = val.make_config(dict(overrides(tag), seed=seed))
            result, _, backend = val.evaluate_split(pkg, "model", cfg, seed, scenario, batch)
            if backend != "lightgbm":
                raise RuntimeError("unexpected backend %r" % backend)
            result["cached_seconds"] = result["seconds"]
            result["seconds"] = round(result["seconds"] + memo.replayed, 1)
            results[tag] = result
            print("[done] %s seed=%d %s %s total=%+.6f shared=%.1fs uncached_estimate=%.1fs" % (
                tag, seed, scenario, batch, result["total"], result["cached_seconds"], result["seconds"]), flush=True)
    return results


def run_batch(tags, jobs, out_dir):
    results = {tag: [] for tag in tags}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        units = [pool.submit(run_unit, seed, scenario, batch, tags)
                 for seed in SEEDS for scenario in SCENARIOS for batch in FOLDS]
        try:
            for unit in as_completed(units):
                for tag, result in unit.result().items():
                    results[tag].append(result)
        except BaseException:
            for unit in units:
                unit.cancel()
            raise
    out_dir.mkdir(parents=True, exist_ok=True)
    env = val.lib_versions()
    commit = val.git_commit()
    for tag, units in results.items():
        units.sort(key=lambda r: (r["seed"], SCENARIOS.index(r["scenario"]), r["val_batch"]))
        name = "ITER40_" + tag
        data = dict(tag=name, method="model", time=datetime.datetime.now().isoformat(timespec="seconds"),
                    git_commit=commit, backend="lightgbm", versions=env, folds=FOLDS, scenarios=SCENARIOS,
                    seeds=SEEDS, config=val.make_config(overrides(tag)),
                    timing="seconds includes replayed fit times; cached_seconds is measured shared wall time",
                    summary=val.summarize_results(units, SCENARIOS, SEEDS), results=units)
        (out_dir / (name + ".json")).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("first", "second"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.jobs <= (os.cpu_count() or 1):
        parser.error("--jobs must be between 1 and the available CPU count")
    versions = {"python": "3.9.6", "numpy": "1.26.4", "pandas": "2.2.3", "scipy": "1.13.1",
                "sklearn": "1.5.2", "lightgbm": "4.5.0", "xgboost": "2.1.4"}
    if val.lib_versions() != versions:
        parser.error("expected official versions %r, got %r" % (versions, val.lib_versions()))
    run_batch(FIRST if args.phase == "first" else SECOND, args.jobs, Path(val.ROOT) / "experiments" / "results")


if __name__ == "__main__":
    main()
