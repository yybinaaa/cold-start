"""复用 ITER-12 预测，在原验证口径内单独重排新店商品。"""
import os
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

from pathlib import Path
import json

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate import ROOT, SCENARIO_WEIGHT, ev, git_commit, lib_versions, make_split, official_metrics
from coldstart.data import load_package
from coldstart.features import SCORE_BAND_LO
from summarize import metric_by_seed
import numpy as np
import pandas as pd
from scipy.stats import rankdata

RESULTS = Path(ROOT) / "experiments" / "results"
PREDS = Path(ROOT) / "experiments" / "preds"
FOLDS = ("B04", "B05")
SEEDS = (1, 2, 3, 4, 5)
MATRIX = {
    "ref": ("ref", "none"),
    "cold_price_presence": ("price_presence", "cold"),
    "cold_no_price": ("price_none", "cold"),  # 只用于隔离参照价有无的贡献
    "cold_missing_state": ("joint_state", "cold"),
    "cold_past_rates": ("past_rates", "cold"),
    "cold_unrated_past_rates": ("past_rates", "cold_unrated"),
}


def load_source(name, expected_cells, versions):
    path = RESULTS / ("ITER12_%s.json" % name)
    result = json.loads(path.read_text(encoding="utf-8"))
    cells = {(m["seed"], m["scenario"], m["val_batch"]): m for m in result["results"]}
    if (result["versions"] != versions or result["backend"] != "lightgbm"
            or set(cells) != expected_cells or len(result["results"]) != len(expected_cells)):
        raise ValueError("来源结果的验证单元或环境不匹配：%s" % path.name)
    return result, cells


def load_predictions(name, seed, scenario, batch, ids):
    path = PREDS / ("ITER12_%s_s%d_%s_%s.csv" % (name, seed, scenario, batch))
    pred = pd.read_csv(path, dtype={"item_id": str}, float_precision="round_trip").set_index("item_id")
    if (not pred.index.is_unique or set(pred.index) != set(ids)
            or not pred["score"].between(0, 1).all()
            or not pred["decision"].isin(["放行", "驳回"]).all()):
        raise ValueError("来源预测不符合验证商品或提交格式：%s" % path.name)
    return pred.loc[ids]


def rerank_scores(base, alternative, selected):
    """候选排序映射到原目标分数槽位；并列使用同一平均名次。"""
    scores = base["score"].copy()
    if selected.any():
        positions = rankdata(alternative.loc[selected, "score"].to_numpy(), method="average")
        slots = np.sort(scores.loc[selected].to_numpy())
        scores.loc[selected] = np.round(np.interp(positions, np.arange(1, len(slots) + 1), slots), 6)
    return scores


def cold_subset_ndcg(truth, score, mask):
    sub = ev.eval_cold(truth, score.to_dict(), dict(zip(score.index, mask)))
    return sub[3] if sub else None


def summarize(rows):
    keys = ("total", "ndcg_part", "ndcg_strat", "ndcg_cold", "dec_score", "dec_raw", "auc_sa", "auc_sa_cold")
    out = {}
    for scenario in SCENARIO_WEIGHT:
        rs = [m for m in rows if m["scenario"] == scenario]
        out[scenario] = {k: float(np.mean([m[k] for m in rs if m[k] is not None])) for k in keys}
    by_seed = metric_by_seed({"results": rows}, "total")
    out["combined_total"] = sum(SCENARIO_WEIGHT[sc] * out[sc]["total"] for sc in SCENARIO_WEIGHT)
    out["combined_by_seed"] = by_seed
    out["combined_seed_std"] = float(np.std(list(by_seed.values()), ddof=1))
    return out


def main():
    source_cells = {(seed, sc, batch) for seed in SEEDS for sc in SCENARIO_WEIGHT for batch in FOLDS}
    versions = lib_versions()
    sources = {name: load_source(name, source_cells, versions) for name, _ in MATRIX.values()}
    pkg = load_package(ROOT)
    rows = {name: [] for name in MATRIX}
    for scenario in SCENARIO_WEIGHT:
        for batch in FOLDS:
            train, test, truth, _, _ = make_split(pkg, batch, scenario)
            ids = test["item_id"].tolist()
            cold = ~test["shop_id"].isin(train["shop_id"]).to_numpy()
            unrated = test["score_band"].map(SCORE_BAND_LO).isna().to_numpy()
            no_price_ref = test["has_price_ref"].eq("0").to_numpy()
            selectors = {"none": np.zeros_like(cold), "cold": cold, "cold_unrated": cold & unrated}
            for seed in SEEDS:
                predictions = {name: load_predictions(name, seed, scenario, batch, ids) for name in sources}
                base = predictions["ref"]
                base_metrics = sources["ref"][1][seed, scenario, batch]
                for name, (source, scope) in MATRIX.items():
                    selected = selectors[scope]
                    pred = base.copy()
                    pred["score"] = rerank_scores(base, predictions[source], selected)
                    if (not pred.loc[~selected, "score"].equals(base.loc[~selected, "score"])
                            or not pred.drop(columns="score").equals(base.drop(columns="score"))):
                        raise ValueError("重排改动了目标池外分数或决策通道")
                    metrics = official_metrics(pred.reset_index(), truth, test, train)
                    for metric in ("dec_score", "dec_raw", "avg_loss", "allow_rate", "dec_sub_cold", "dec_sub_warm"):
                        if metrics[metric] != base_metrics[metric]:
                            raise ValueError("决策指标偏离原基准：%s / %s" % (name, metric))
                    if name == "ref" and any(metrics[m] != base_metrics[m]
                                             for m in ("total", "ndcg_part", "ndcg_cold", "ndcg_strat")):
                        raise ValueError("基准排序未精确复现")
                    metrics.update({
                        "scenario": scenario, "val_batch": batch, "seed": seed, "n_train": len(train),
                        "selected": int(selected.sum()),
                        "changed": int(pred["score"].ne(base["score"]).sum()),
                        "n_cold_unrated": int((cold & unrated).sum()),
                        "n_cold_no_price_ref": int((cold & no_price_ref).sum()),
                        "ndcg_cold_unrated": cold_subset_ndcg(truth, pred["score"], cold & unrated),
                        "ndcg_cold_rated": cold_subset_ndcg(truth, pred["score"], cold & ~unrated),
                        "ndcg_cold_no_price_ref": cold_subset_ndcg(truth, pred["score"], cold & no_price_ref),
                        "ndcg_cold_with_price_ref": cold_subset_ndcg(truth, pred["score"], cold & ~no_price_ref),
                    })
                    rows[name].append(metrics)
    for name, (source, scope) in MATRIX.items():
        result_source = sources[source][0]
        tag = "ITER13_" + name
        result = {
            "tag": tag, "method": "held_out_rerank", "git_commit": git_commit(), "backend": "lightgbm",
            "versions": versions, "folds": list(FOLDS), "scenarios": list(SCENARIO_WEIGHT), "seeds": list(SEEDS),
            "source_tag": result_source["tag"], "source_commit": result_source["git_commit"],
            "target_pool": scope, "summary": summarize(rows[name]), "results": rows[name],
        }
        with (RESULTS / (tag + ".json")).open("w", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")


if __name__ == "__main__":
    main()
