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
