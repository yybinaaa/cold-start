#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""终评提交入口。

接口契约（组织者按此调用）:
    python3 predict.py --data-dir <数据目录> --out submission.csv

只读取 --data-dir 与本文件所在目录（coldstart/ 代码）；无网络；仅 CPU；确定性。
模型与特征见 coldstart/，配置见 coldstart/config.py（与 experiments/validate.py 共用）。
"""
import os

# 必须在导入 numpy / sklearn / lightgbm 之前固定线程数：保证确定性，并按单核预算设计
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from coldstart import pipeline  # noqa: E402
from coldstart.config import make_config  # noqa: E402
from coldstart.data import load_data_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--out", default="submission.csv")
    a = ap.parse_args()

    t0 = time.time()
    cfg = make_config()
    d = load_data_dir(a.data_dir)
    aux = {"shop": d["shop"], "shop_hist": d["shop_hist"], "cat_trend": d["cat_trend"]}
    # 终评：测试样本店铺历史取自身批次行（沙箱 B07 行 = B05 末状态，无需额外滞后）
    pred, info = pipeline.run(d["train"], d["test"], aux, cfg, test_hist_lag=0)
    pipeline.write_submission(pred, a.out)
    print("已写入 %s（%d 行，backend=%s，%d 个特征，n_bags=%d，calibration=%s，margin=%+.2f，%.1fs）"
          % (a.out, len(pred), info["backend"], info["n_features"], cfg["n_bags"], cfg["calibration"],
             info["margin"], time.time() - t0))
    wd = info.get("warm_decision")
    if wd is None:
        print("老店决策模型：未配置")
    elif wd["applied"]:
        print("老店决策模型：启用（批次间隔 %d ≥ %d，覆盖 %d 件老店商品）" % (wd["max_gap"], wd["min_gap"], wd["n_applied"]))
    else:
        print("老店决策模型：跳过（批次间隔 %d < %d）" % (wd["max_gap"], wd["min_gap"]))


if __name__ == "__main__":
    main()
