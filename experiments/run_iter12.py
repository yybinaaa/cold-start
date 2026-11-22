"""用同一验证入口跑 ITER-12 的配对五种子矩阵。"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MATRIX = {
    "ref": [],
    "score_none": ["--drop-features", "score_band"],
    "score_presence": ["--drop-features", "score_band", "--add-groups", "score_availability"],
    "score_flag": ["--add-groups", "score_availability"],
    "price_none": ["--drop-groups", "price"],
    "price_presence": [
        "--drop-features", "log_price,price_pct_cate,log_price_rel_cate,price_pct_group",
    ],
    "joint_state": ["--add-groups", "missing_state"],
    "past_rates": ["--add-groups", "missing_context"],
    "attr_coverage": ["--add-groups", "attr_coverage"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--max-seconds", type=int, help="整轮运行预算，超时停止本轮子进程")
    parser.add_argument("configs", nargs="*", metavar="CONFIG", help="指定矩阵子集；默认全部")
    args = parser.parse_args()
    configs = args.configs or list(MATRIX)
    if len(set(configs)) != len(configs) or any(x not in MATRIX for x in configs):
        parser.error("每个配置只能出现一次，可选配置：%s" % ", ".join(MATRIX))
    if not 1 <= args.jobs <= (os.cpu_count() or 1):
        parser.error("--jobs 必须介于 1 和本机逻辑核心数之间")
    if args.max_seconds is not None and args.max_seconds <= 0:
        parser.error("--max-seconds 必须为正整数")
    deadline = time.monotonic() + args.max_seconds if args.max_seconds else None
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    log_dir = ROOT / "experiments" / "preds"
    log_dir.mkdir(exist_ok=True)

    def run(name):
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            raise TimeoutError("整轮运行预算已耗尽")
        tag = "ITER12_" + name
        cmd = [
            sys.executable, "-X", "utf8", "-u", "experiments/validate.py",
            "--tag", tag, "--seeds", "1,2,3,4,5", "--set", "backend=lightgbm", "--save-pred",
        ] + MATRIX[name]
        with (log_dir / (tag + ".log")).open("wb") as log:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                           timeout=remaining, check=True)

    failed = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        pending = {pool.submit(run, name): name for name in configs}
        for future in as_completed(pending):
            name = pending[future]
            try:
                future.result()
                print("%s 完成" % name, flush=True)
            except (OSError, subprocess.SubprocessError) as exc:
                print("%s 失败：%s；日志 experiments/preds/ITER12_%s.log" % (name, exc, name),
                      file=sys.stderr, flush=True)
                failed.append(name)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
