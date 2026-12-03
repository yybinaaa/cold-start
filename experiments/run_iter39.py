"""Run the two ITER-39 cohorts with validate.py, reusing identical fits within each unit."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, redirect_stdout
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from audit_iter38 import FOLDS, SEEDS, WEIGHT
import validate as val
from coldstart import features

FIRST = ("ref", "s2s_mix", "st_lab", "st_hist", "st_all", "s2s_st", "s2s_mix_cold", "i2i")
SECOND = ("s2s_snap", "s2s_mix_oof", "s2s_mix_tiers", "s2s_mix_k50", "s2s_mix_rank", "s2s_i2i",
          "st_lab_new", "st_hist_fill")
S2S, I2I, ST = "shop_knn", "item_knn", "shop_type"
MATRIX = {
    "ref": ((), {}),
    "s2s_snap": ((S2S,), {"s2s_vec": "snap"}),
    "s2s_mix": ((S2S,), {}),
    "s2s_mix_cold": ((S2S,), {"s2s_scope": "cold"}),
    "s2s_mix_oof": ((S2S,), {"knn_mode": "oof"}),
    "s2s_mix_tiers": ((S2S,), {"s2s_output": "tiers"}),
    "s2s_mix_k50": ((S2S,), {"s2s_k": 50}),
    "s2s_mix_rank": ((), {"rank_extra_groups": [S2S]}),
    "i2i": ((I2I,), {}),
    "s2s_i2i": ((S2S, I2I), {}),
    "st_lab": ((ST,), {"st_variant": "lab"}),
    "st_lab_new": ((ST,), {"st_variant": "lab", "st_lab_scope": "new"}),
    "st_hist": ((ST,), {"st_variant": "hist"}),
    "st_hist_fill": ((ST,), {"st_variant": "hist", "st_hist_mode": "fill"}),
    "st_all": ((ST,), {}),
    "s2s_st": ((S2S, ST), {}),
}
FEATURE_OPTIONS = {S2S: ("s2s_vec", "s2s_k", "s2s_output", "s2s_scope", "knn_mode"),
                   I2I: ("i2i_k", "knn_mode"),
                   ST: ("st_variant", "st_key", "st_min_shops", "st_lab_scope", "st_hist_mode")}


class FitCache:
    """Memoize raw stages for one seed and split without persisting features or labels."""

    def __init__(self):
        self.replayed = 0.0

    def _key(self, name, options):
        cfg = options.pop("cfg")
        if name == "text_probs":
            used = {k: cfg[k] for k in ("text", "text_test")}
        elif name in ("shop_neighbor_features", "item_neighbor_features"):
            group = S2S if name == "shop_neighbor_features" else I2I
            used = {k: cfg[k] for k in FEATURE_OPTIONS[group] if k != "knn_mode"}
            if group == S2S:
                used["te_smoothing"] = cfg["te_smoothing"]
        else:
            active = set(cfg["feature_groups"])
            if options["with_rank"]:
                active.update(cfg["rank_extra_groups"])
            irrelevant = set().union(*(set(v) for k, v in FEATURE_OPTIONS.items() if k not in active))
            relevant = set().union(*(set(v) for k, v in FEATURE_OPTIONS.items() if k in active))
            used = {k: v for k, v in cfg.items() if k not in irrelevant - relevant}
            aux = options.pop("aux")
            options["cutoff"] = (len(aux["shop_hist"]), len(aux["cat_trend"]))
        for key in ("allx", "train", "test"):
            if key in options:
                options[key] = tuple(options[key]["item_id"])
        raw = pickle.dumps((options, json.dumps(used, sort_keys=True)), protocol=4)
        return hashlib.sha256(raw).digest()

    def wrap(self, fn):
        cache = {}
        signature = inspect.signature(fn)

        def call(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            key = self._key(fn.__name__, dict(bound.arguments))
            if key in cache:
                result, seconds = cache[key]
                self.replayed += seconds
                return result
            started, replayed = time.perf_counter(), self.replayed
            result = fn(*args, **kwargs)
            cache[key] = (result, time.perf_counter() - started + self.replayed - replayed)
            return result

        return call


def run_unit(seed, scenario, fold, tags, scratch_root):
    memo = FitCache()
    pkg = val.load_package(val.ROOT)
    outputs = {}
    print("[start] seed=%d %s %s" % (seed, scenario, fold), flush=True)
    with TemporaryDirectory(dir=scratch_root) as temp, ExitStack() as stack:
        stack.enter_context(patch.object(val, "load_package", lambda _: pkg))
        for mod, name in ((val.pipeline, "fit_bagged"), (features, "text_probs"),
                          (features, "shop_neighbor_features"), (features, "item_neighbor_features")):
            stack.enter_context(patch.object(mod, name, memo.wrap(getattr(mod, name))))
        log = io.StringIO()
        for tag in tags:
            memo.replayed = 0.0
            name = "ITER39_" + tag
            groups, overrides = MATRIX[tag]
            argv = ["--tag", name, "--seeds", str(seed), "--scenarios", scenario, "--folds", fold,
                    "--out-dir", temp, "--record-proba-digest", "--set", "backend=lightgbm",
                    "--add-groups", ",".join(groups)]
            for key, value in overrides.items():
                argv.extend(("--set", key + "=" + json.dumps(value)))
            try:
                with redirect_stdout(log):
                    val.main(argv)
            except Exception as error:
                raise RuntimeError("%s seed=%d %s %s" % (tag, seed, scenario, fold)) from error
            part = json.loads((Path(temp) / (name + ".json")).read_text(encoding="utf-8"))
            m = part["results"][0]
            m["cached_seconds"] = m["seconds"]
            m["seconds"] = round(m["seconds"] + memo.replayed, 1)
            outputs[tag] = part
            print("[done] %s seed=%d %s %s total=%+.6f shared=%.1fs uncached_estimate=%.1fs" % (
                tag, seed, scenario, fold, m["total"], m["cached_seconds"], m["seconds"]), flush=True)
    return outputs


def merge(parts):
    np = val.np
    meta = parts[0]
    for part in parts[1:]:
        for key in ("tag", "backend", "versions", "git_commit", "config"):
            if part[key] != meta[key]:
                raise RuntimeError("分片的 %s 不一致：%s" % (key, meta["tag"]))
    results = sorted((p["results"][0] for p in parts),
                     key=lambda r: (r["seed"], list(WEIGHT).index(r["scenario"]), r["val_batch"]))
    keys = ("total", "ndcg_part", "ndcg_strat", "ndcg_cold", "dec_score", "dec_raw", "auc_sa", "auc_sa_cold")
    summary = {sc: {k: float(np.mean([r[k] for r in results if r["scenario"] == sc and r[k] is not None]))
                    for k in keys} for sc in WEIGHT}
    summary["combined_total"] = sum(w * summary[sc]["total"] for sc, w in WEIGHT.items())
    summary["combined_by_seed"] = {str(seed): sum(w * float(np.mean([r["total"] for r in results
        if r["seed"] == seed and r["scenario"] == sc])) for sc, w in WEIGHT.items()) for seed in SEEDS}
    summary["combined_seed_std"] = float(np.std(list(summary["combined_by_seed"].values()), ddof=1))
    return dict(meta, seeds=SEEDS, scenarios=list(WEIGHT), folds=FOLDS, summary=summary, results=results,
                timing="seconds includes replayed fit times; cached_seconds is measured shared wall time")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("first", "second"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.jobs <= (os.cpu_count() or 1):
        parser.error("--jobs exceeds available CPUs or is not positive")
    expected = {"python": "3.9.6", "numpy": "1.26.4", "pandas": "2.2.3", "scipy": "1.13.1",
                "sklearn": "1.5.2", "lightgbm": "4.5.0", "xgboost": "2.1.4"}
    if val.lib_versions() != expected:
        parser.error("expected %r; got %r" % (expected, val.lib_versions()))
    root = Path(val.ROOT) / "experiments"
    scratch = root / "preds" / "iter39"
    scratch.mkdir(parents=True, exist_ok=True)
    tags = FIRST if args.phase == "first" else SECOND
    parts = {tag: [] for tag in tags}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        units = [pool.submit(run_unit, seed, sc, fold, tags, scratch)
                 for seed in SEEDS for sc in WEIGHT for fold in FOLDS]
        try:
            for t in as_completed(units):
                for tag, data in t.result().items():
                    parts[tag].append(data)
        except BaseException:
            for unit in units:
                unit.cancel()
            raise
    for tag, data in parts.items():
        path = root / "results" / ("ITER39_" + tag + ".json")
        path.write_text(json.dumps(merge(data), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
