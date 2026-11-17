# AGENTS.md · 给执行代理（Codex 等）的仓库规则

## 项目一句话
O1「爆品早知道」：只用上架当天可得的信息，给新品打上新优先级分（`score`），并判放行 / 驳回（`decision`）。
终评提交的是**代码**：组织者在看不到的隐藏批 B07 上运行一次 `predict.py`。

必读：`README.md`（规则与评分）→ `data_dictionary.md`（字段口径）→ `docs/ITERATION_LOG.md`（已有结论与约定）。

## 目录
| 路径 | 说明 | 能否修改 |
|---|---|---|
| `*.csv`、`evaluate.py`、`make_local_datadir.py`、`validate_submission.py`、`baseline.py`、`README.md`、`data_dictionary.md`、`MANIFEST.json` | 官方赛题包 | ❌ 不得修改 |
| `predict.py` | 终评入口（接口固定：`--data-dir`、`--out`） | ✅ 只改实现，不改接口 |
| `coldstart/` | 流水线：data / features / model / decision / pipeline / config | ✅ |
| `experiments/` | 验证脚本、实验矩阵、自检、结果 JSON | ✅ |
| `docs/ITERATION_LOG.md` | 实验台账 | ✅ 每次迭代必须更新 |

## 运行环境（与终评一致）
Python **3.9.6**、numpy **1.26.4**、pandas **2.2.3**、scipy **1.13.1**、scikit-learn **1.5.2**、lightgbm **4.5.0**、xgboost **2.1.4**。
建议：`python3.9 -m venv .venv && .venv/bin/pip install numpy==1.26.4 pandas==2.2.3 scipy==1.13.1 scikit-learn==1.5.2 lightgbm==4.5.0 xgboost==2.1.4`
- 代码必须兼容 Python 3.9 语法（不用 `match`、不用运行时求值的 `X | Y` 类型注解等）。
- `coldstart/` 与 `predict.py` 只能导入标准库 + 上面 6 个库。
- 实验结果必须写明 backend；`backend=auto` 在官方环境下即 lightgbm。

## 红线（违反即作废）
1. **禁止时间穿越**：`shop_hist_monthly` 与 `category_trend.demand_index` 只能取 `batch ≤ 商品上架批次` 的行，统一通过 `coldstart/data.py` 的 `join_*` 函数获取，不要另写 join。
2. **禁止编号 / 行序特征**：不得用 `item_id` / `shop_id` / `supplier_id` / `cate_code` 的编号大小或文件行号做特征。
3. **禁止读真值**：`predict.py` 只读 `--data-dir` 与自身目录。不得把验证批真值或由它衍生的映射写进代码或权重文件。
4. **确定性**：同输入必须逐字节同输出。固定种子；`predict.py` 已在导入数值库前设置单线程，不要去掉。
5. **资源**：单核 ≤ 10 分钟、内存 ≤ 8GB、无网络。

## 工作流（一次迭代）
1. 领取 issue（标题 `ITER-XX ...`），从最新 `main` 建分支 `iter-XX/<desc>`。
2. 按 issue 步骤执行。实验一律走 `experiments/validate.py`（验证协议见日志 §1.2，**不得私自改协议**），tag 用 `ITERXX_<简述>`。
3. 并行跑实验时，并行进程数 ≤ CPU 核数（每个进程都是单线程）。
4. 汇总：`python3 experiments/summarize.py --ref <基准tag> --glob 'ITERXX_*'`。ITER-02 起，比较改动时实验和基准都用 `--seeds 1,2,3`，按日志 §1.3 的"配对多种子判定"下结论。
   - 要改默认配置时，先用 `python3 experiments/time_config.py --data-dir <public data-dir> --set ...` 测候选配置的耗时与确定性，改完后再跑 `selfcheck.sh`。
   - 看单项指标（如新店 NDCG / 新店决策）的配对差：`summarize.py ... --metrics ndcg_cold,dec_sub_cold`（ITER-08 起）。
   - 终评资源预算：`python3 experiments/resource_check.py --data-dir <public data-dir>`（墙钟、CPU、峰值内存）。
5. 更新 `docs/ITERATION_LOG.md`：总览表加行、§4 按模板追加条目、新事实 / 被证伪的假设追加到 §3。
6. 改了 `coldstart/` 或 `predict.py` 的，提交前必须跑 `bash experiments/selfcheck.sh` 并全部通过。
7. 提交 `experiments/results/ITERXX_*.json`（不要提交 `experiments/preds/`、临时 data-dir、真值文件）。
8. 开 PR，标题同 issue，正文写 `Closes #<issue>`，并附上汇总表和结论。

## 改默认配置的门槛
只有满足日志 §1.3 的条件（`combined_total` 超出噪声带，且 hidden 场景不退步）才能改 `coldstart/config.py` 的默认值，并在日志里写"进入默认：是"。在验证批上扫出来的阈值类参数只能做诊断。
