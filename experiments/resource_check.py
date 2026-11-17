#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""终评资源预算检查：用默认配置跑 predict.py（与终评同一入口），记录墙钟时间、CPU 时间、峰值内存。

终评预算：单核 ≤ 10 分钟、内存 ≤ 8GB。predict.py 已在导入数值库前固定单线程，
所以"墙钟 ≈ CPU 时间"说明确实是单核在跑；两者差很多说明有多线程或 I/O 等待，需要排查。

用法：
  python3 make_local_datadir.py --src . --out /tmp/o1_pub --mode public
  python3 experiments/resource_check.py --data-dir /tmp/o1_pub --runs 2

峰值内存：POSIX 用 resource.getrusage；Windows 上装了 psutil 就轮询子进程 RSS，否则只报时间。
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_once(data_dir, out):
    cmd = [sys.executable, "-W", "ignore", os.path.join(ROOT, "predict.py"), "--data-dir", data_dir, "--out", out]
    t0 = time.time()
    peak_mb = None
    try:
        import resource  # POSIX
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
        rss = after.ru_maxrss
        peak_mb = rss / 1024.0 if sys.platform != "darwin" else rss / 1024.0 / 1024.0
    except ImportError:  # Windows
        cpu = None
        try:
            import psutil
            p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL)
            proc, peak = psutil.Process(p.pid), 0
            while p.poll() is None:
                try:
                    peak = max(peak, proc.memory_info().rss)
                    cpu = sum(proc.cpu_times()[:2])
                except psutil.Error:
                    pass
                time.sleep(0.2)
            if p.returncode:
                raise subprocess.CalledProcessError(p.returncode, cmd)
            peak_mb = peak / 1024.0 / 1024.0
        except ImportError:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return time.time() - t0, cpu, peak_mb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--runs", type=int, default=2)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp()
    rows = []
    for i in range(a.runs):
        wall, cpu, mem = run_once(a.data_dir, os.path.join(tmp, "sub%d.csv" % i))
        rows.append((wall, cpu, mem))
        print("run %d: 墙钟 %.1fs  CPU %s  峰值内存 %s" % (
            i + 1, wall, "%.1fs" % cpu if cpu is not None else "未知",
            "%.0f MB" % mem if mem is not None else "未知（无 resource/psutil）"))
    outs = [open(os.path.join(tmp, "sub%d.csv" % i), "rb").read() for i in range(a.runs)]
    same = all(o == outs[0] for o in outs)
    worst = max(r[0] for r in rows)
    print("逐字节一致：%s；最慢一次 %.1fs（预算 600s，余量 %.1f 倍）" % (same, worst, 600.0 / worst))
    if not same or worst > 600:
        sys.exit("[FAIL] 不满足终评预算或不确定")


if __name__ == "__main__":
    main()
