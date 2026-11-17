#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在改默认配置之前，测候选配置在终评链路上的耗时与确定性。

predict.py 只认 coldstart/config.py 的默认值；这个脚本用同样的 pipeline、同样的 data-dir，
但允许 --set 覆盖配置，连续跑两次，比对输出是否逐字节一致、记录单次耗时。

用法：
  python3 make_local_datadir.py --src . --out /tmp/o1_pub --mode public
  python3 experiments/time_config.py --data-dir /tmp/o1_pub --set n_bags=5 --set calibration=vector \
      --set margin_mode=nested
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from coldstart import pipeline  # noqa: E402
from coldstart.config import make_config  # noqa: E402
from coldstart.data import load_data_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--set", action="append")
    ap.add_argument("--runs", type=int, default=2)
    a = ap.parse_args()
    overrides = {}
    for s in a.set or []:
        k, v = s.split("=", 1)
        try:
            overrides[k] = json.loads(v)
        except ValueError:
            overrides[k] = v
    cfg = make_config(overrides)
    d = load_data_dir(a.data_dir)
    aux = {k: d[k] for k in ("shop", "shop_hist", "cat_trend")}
    hashes, secs = [], []
    tmp = tempfile.mkdtemp()
    for i in range(a.runs):
        t0 = time.time()
        pred, info = pipeline.run(d["train"], d["test"], aux, cfg)
        path = os.path.join(tmp, "run%d.csv" % i)
        pipeline.write_submission(pred, path)
        secs.append(time.time() - t0)
        with open(path, "rb") as f:
            hashes.append(hashlib.md5(f.read()).hexdigest())
    same = len(set(hashes)) == 1
    print(json.dumps({"overrides": overrides, "backend": info["backend"], "seconds": [round(s, 1) for s in secs],
                      "identical": same, "margin": info["margin"], "nested_batches": info["nested_batches"],
                      "calibration": info["calibration"]}, ensure_ascii=False, indent=2))
    if not same:
        sys.exit("[FAIL] 两次输出不一致")
    if max(secs) > 600:
        sys.exit("[FAIL] 单次超过 600 秒")


if __name__ == "__main__":
    main()
