#!/usr/bin/env python3
"""用公开集测 ITER-22 候选的确定性、耗时及终评入口峰值内存。"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_iter22 import TRIALS
from summarize import load


ROOT = Path(__file__).resolve().parent.parent
CONFIG_LINE = "    cfg = make_config()"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=TRIALS)
    args = ap.parse_args()
    overrides = TRIALS[args.tag][0]
    if load(args.tag)["config"]["warm_decision_overrides"] != overrides:
        raise ValueError("耗时测试与验证矩阵的覆盖项不一致")

    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    py = [sys.executable, "-X", "utf8", "-W", "ignore"]
    with TemporaryDirectory(prefix="iter22-bench-") as temp:
        temp = Path(temp)
        env.update(TMP=str(temp), TEMP=str(temp), TMPDIR=str(temp))
        data = temp / "public"
        subprocess.run(py + ["make_local_datadir.py", "--src", ".", "--out", str(data), "--mode", "public"],
                       cwd=ROOT, env=env, check=True)
        config_arg = "warm_decision_overrides=" + json.dumps(overrides)
        subprocess.run(py + ["experiments/time_config.py", "--data-dir", str(data), "--set", config_arg],
                       cwd=ROOT, env=env, check=True)

        # 令临时 predict.py 在原有入口中显式读取和计时一致的覆盖项。
        source = (ROOT / "predict.py").read_text(encoding="utf-8")
        if source.count(CONFIG_LINE) != 1:
            raise ValueError("无法定位 predict.py 的配置读取")
        config = {"warm_decision_overrides": overrides}
        source = source.replace(CONFIG_LINE, "    cfg = make_config(%r)" % config)
        (temp / "predict.py").write_text(source, encoding="utf-8")
        shutil.copytree(ROOT / "coldstart", temp / "coldstart", ignore=shutil.ignore_patterns("__pycache__"))
        (temp / "experiments").mkdir()
        shutil.copy2(ROOT / "experiments/resource_check.py", temp / "experiments")
        subprocess.run(py + ["experiments/resource_check.py", "--data-dir", str(data), "--runs", "1"],
                       cwd=temp, env=env, check=True)


if __name__ == "__main__":
    main()
