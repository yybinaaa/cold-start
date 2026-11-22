#!/usr/bin/env bash
# 提交前自检：模拟终评链路 + 确定性 + 格式 + 耗时 + Python 3.9 语法。任何一步失败即非零退出。
# 用法：bash experiments/selfcheck.sh
set -euo pipefail
cd "$(dirname "$0")/.."
TMP=${TMP_DIR:-/tmp/o1_selfcheck}
rm -rf "$TMP" && mkdir -p "$TMP"

echo "== 环境"
python3 -c "import sys,numpy,pandas,scipy,sklearn;print('python',sys.version.split()[0],'numpy',numpy.__version__,'pandas',pandas.__version__,'scipy',scipy.__version__,'sklearn',sklearn.__version__)"
python3 -c "import lightgbm;print('lightgbm',lightgbm.__version__)" 2>/dev/null || echo "lightgbm 未安装（将使用 sklearn 后端，与官方环境不一致）"

echo "== 组装 data-dir（官方 make_local_datadir.py）"
python3 make_local_datadir.py --src . --out "$TMP/val" --mode val --val-batch B05 > /dev/null
python3 make_local_datadir.py --src . --out "$TMP/pub" --mode public > /dev/null

echo "== 验证批 B05：运行两次并比对"
python3 -W ignore predict.py --data-dir "$TMP/val" --out "$TMP/val1.csv"
python3 -W ignore predict.py --data-dir "$TMP/val" --out "$TMP/val2.csv"
cmp "$TMP/val1.csv" "$TMP/val2.csv" && echo "[OK] 验证批输出逐字节一致"
python3 evaluate.py --pred "$TMP/val1.csv" --truth "$TMP/val_truth.csv" \
    --items "$TMP/val/test.csv" --train "$TMP/val/train.csv" | tail -1

echo "== 公开集：运行两次并比对 + 格式校验 + 耗时"
start=$(date +%s)
python3 -W ignore predict.py --data-dir "$TMP/pub" --out "$TMP/pub1.csv"
end=$(date +%s)
python3 -W ignore predict.py --data-dir "$TMP/pub" --out "$TMP/pub2.csv"
cmp "$TMP/pub1.csv" "$TMP/pub2.csv" && echo "[OK] 公开集输出逐字节一致"
python3 validate_submission.py --pred "$TMP/pub1.csv" --items test_public.csv
echo "[INFO] 公开集单次运行 $((end - start)) 秒（上限 600 秒）"
[ $((end - start)) -lt 600 ]

echo "== 隔两批链路（ITER-32：终评隐藏集 B07 走的老店决策分支）：运行两次并比对 + 格式校验"
# 验证目录去掉训练集最晚一批（B04），测试批 B05 与训练集隔两批。只检查链路能跑通、确定、格式合规，不计分。
python3 - "$TMP/val" "$TMP/gap2" <<'EOF'
import csv, os, shutil, sys
src, dst = sys.argv[1], sys.argv[2]
shutil.copytree(src, dst)
path = os.path.join(dst, "train.csv")
with open(path, encoding="utf-8-sig", newline="") as f:
    rows = list(csv.reader(f))
j = rows[0].index("listing_batch")
last = max(r[j] for r in rows[1:])
keep = [rows[0]] + [r for r in rows[1:] if r[j] != last]
with open(path, "w", encoding="utf-8", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(keep)
print("[INFO] 隔两批目录：去掉训练批 %s，剩 %d 行" % (last, len(keep) - 1))
EOF
python3 -W ignore predict.py --data-dir "$TMP/gap2" --out "$TMP/gap2_1.csv" | tee "$TMP/gap2_1.log"
python3 -W ignore predict.py --data-dir "$TMP/gap2" --out "$TMP/gap2_2.csv" > /dev/null
cmp "$TMP/gap2_1.csv" "$TMP/gap2_2.csv" && echo "[OK] 隔两批输出逐字节一致"
python3 validate_submission.py --pred "$TMP/gap2_1.csv" --items "$TMP/gap2/test.csv"
if grep -q "老店决策模型：跳过" "$TMP/gap2_1.log"; then
    echo "[FAIL] 隔两批时老店决策模型被跳过（warm_decision_min_gap 大于 2？）"; exit 1
fi

echo "== Python 3.9 语法 / 禁用导入"
python3 - <<'EOF'
import ast, glob
files = glob.glob("coldstart/*.py") + ["predict.py"]
allowed = {"numpy", "pandas", "scipy", "sklearn", "lightgbm", "xgboost", "coldstart"}
import sys
std = set(getattr(sys, "stdlib_module_names", ()))
bad = []
for f in files:
    tree = ast.parse(open(f, encoding="utf-8").read(), feature_version=(3, 9))
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module.split(".")[0]]
        for n in names:
            if n not in allowed and (std and n not in std):
                bad.append((f, n))
if bad:
    raise SystemExit("[FAIL] 不允许的导入: %s" % bad)
print("[OK] Python 3.9 语法通过，无不允许的导入")
EOF
echo "== 自检全部通过"
