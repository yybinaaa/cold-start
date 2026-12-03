"""Run ITER-42 through the official five-seed validation protocol."""
import argparse
import hashlib
import os
import pickle

from run_iter41 import FitCache as SharedCache, OFFICIAL_VERSIONS, run_matrix, val

FIRST = ("ref", "W2", "CAL_c", "FT_s", "FT_sd", "SEP_sd")
SECOND = ("W3", "CAL_cf", "FT_sd_warm", "SEP_s")


def overrides(tag):
    opts = {"backend": "lightgbm"}
    if tag == "ref":
        return opts
    if tag in ("W2", "W3"):
        return dict(opts, cold_sample_weight=int(tag[1]))
    if tag in ("CAL_c", "CAL_cf"):
        opts["calib.segment_by"] = "cold" if tag == "CAL_c" else "cold_fulfillment"
        return opts
    cold = {"n_bags": 3, "xgb_bags": 0}
    if tag.startswith("FT_"):
        cold["cold_finetune"] = {"rounds": 100, "base": "warm" if tag.endswith("_warm") else "all",
                                 "lr_scale": 0.5}
    elif tag.startswith("SEP_"):
        cold["train_rows"] = "cold"
    else:
        raise ValueError("unknown ITER-42 tag %r" % tag)
    opts["cold_score_overrides"] = cold
    if "_sd" in tag:
        opts["cold_decision_overrides"] = cold
    return opts


class FitCache(SharedCache):
    """Keep continuation settings in classifier keys and share exact ranking fits."""

    def _key(self, name, options):
        cfg = options["cfg"]
        if name == "fit_predict_rank":
            options["cfg"] = {key: cfg[key] for key in ("gbdt", "rank", "rank_model", "seed", "n_threads", "backend")}
            for key in ("Xtr", "Xte"):
                options[key] = options[key].to_records(index=False)
            return hashlib.sha256(pickle.dumps(options, protocol=4)).digest()
        if name == "fit_predict_proba" and options["cold_rows"] is not None:
            options["cold_finetune"] = cfg["cold_finetune"]
        if name == "fit_bagged":
            cal = {k: v for k, v in cfg["calib"].items() if k != "segment_by"}
            cfg = dict(cfg, calib=cal)
            if not cfg["cold_finetune"]["rounds"]:
                cfg["cold_finetune"] = {"rounds": 0}
            options["cfg"] = cfg
        return super()._key(name, options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("first", "second"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.jobs <= (os.cpu_count() or 1):
        parser.error("--jobs must be between 1 and the available CPU count")
    if val.lib_versions() != OFFICIAL_VERSIONS:
        parser.error("expected %r; got %r" % (OFFICIAL_VERSIONS, val.lib_versions()))
    run_matrix(FIRST if args.phase == "first" else SECOND, args.jobs, prefix="ITER42_",
               config_for=overrides, cache_type=FitCache, extra_model_stages=("fit_predict_rank",))


if __name__ == "__main__":
    main()
