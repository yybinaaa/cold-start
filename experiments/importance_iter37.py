"""ITER-37：主五分类的特征重要性（gain，5 个种子平均），给出最不重要的 5 / 10 / 15 列，供"删特征"配置使用。

只用 B01–B03 的训练商品拟合（make_split(B04, public) 的训练集），不碰任何验证批（B04 / B05）的标签，
避免"删哪几列"本身用到验证答案。结果写到 experiments/results/ITER37_importance.json。
"""
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate import ROOT, lib_versions, make_split  # noqa: E402
from coldstart.config import make_config  # noqa: E402
from coldstart.data import load_package  # noqa: E402
from coldstart.features import build_features  # noqa: E402
from coldstart.model import fit_predict_proba  # noqa: E402
import numpy as np  # noqa: E402

SEEDS = (1, 2, 3, 4, 5)
KS = (5, 10, 15)


def main():
    pkg = load_package(str(ROOT))
    train, test, _, aux, lag = make_split(pkg, "B04", "public")
    batches = sorted(set(train["listing_batch"]))
    if batches != ["B01", "B02", "B03"]:
        raise SystemExit("[FAIL] 训练批应为 B01–B03，实际 %s" % batches)
    shares = []
    names = None
    for seed in SEEDS:
        cfg = make_config({"backend": "lightgbm", "seed": seed})
        Xtr, ytr, Xte, cats = build_features(train, test, aux, cfg, test_hist_lag=lag)
        _, backend, model = fit_predict_proba(Xtr, ytr, Xte, cats, cfg)
        if backend != "lightgbm":
            raise SystemExit("[FAIL] 需要 lightgbm 后端")
        b = model.booster_
        n = b.feature_name()
        if names is None:
            names = n
        elif n != names:
            raise SystemExit("[FAIL] 各种子的特征列不一致")
        g = np.asarray(b.feature_importance(importance_type="gain"), dtype=float)
        shares.append(g / g.sum())
        print("seed %d：%d 列" % (seed, len(n)))
    mean = np.mean(shares, axis=0)
    order = sorted(range(len(names)), key=lambda i: (mean[i], names[i]))
    ranked = [{"feature": names[i], "gain_share": float(mean[i]),
               "per_seed": [float(s[i]) for s in shares]} for i in order]
    out = {"train_batches": batches, "seeds": list(SEEDS), "versions": lib_versions(),
           "importance_ascending": ranked}
    for k in KS:
        out["drop%d" % k] = [r["feature"] for r in ranked[:k]]
    path = Path(ROOT) / "experiments" / "results" / "ITER37_importance.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("\n| 排名 | 特征 | gain 占比 |\n|---:|---|---:|")
    for j, r in enumerate(ranked[:20], 1):
        print("| %d | %s | %.4f%% |" % (j, r["feature"], 100 * r["gain_share"]))
    for k in KS:
        print("drop%d：%s（合计占比 %.3f%%）" % (k, ",".join(out["drop%d" % k]), 100 * sum(r["gain_share"] for r in ranked[:k])))
    print("写出 %s" % path)


if __name__ == "__main__":
    main()
