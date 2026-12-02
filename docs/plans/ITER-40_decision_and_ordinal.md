# ITER-40 方案：档位先验偏移校正 / 有序档位 / 代价敏感直接决策

> 状态：方案，待 Codex 实现与执行（issue 见 PR 说明）。起草：Claude，2026-12-02。
> 时间：初赛 12-09 截止，**12-07 之后不再改默认配置**。本轮可与 ITER-39（#94）并行，两者都以当前默认 v1.2（ITER-36）为基准；若 ITER-39 先采用，见第 6 节“叠加核对”。

## 1. 三个方向与依据

| 方向 | 改哪里 | 依据 | 风险 |
|---|---|---|---|
| A 先验偏移校正 | 只改决策（可选也改排序分） | B05 老店商品 D 档占 10%，训练集 21%；放行阈值按训练分布校准。用测试批自身的预测概率（无标签）估计本批档位比例，再调整概率 | 概率校准不准时 EM 会校正过头 |
| B 有序档位 | 只改排序分（一个变体也改决策） | S > A > B > C > D 有序，五分类不知道“错成 A”比“错成 D”更接近 S | 与 ITER-37 同属“加模型”，预期小 |
| C 代价敏感直接决策 | 只改决策 | 题目第三问“把预测转成决策”；现链路是“估概率 → 校准 → 期望代价”，另一条路是直接学“放行是否更划算” | 两条路线可能各有优劣，结论本身可写进报告 |

已查实验台账：三个方向都没做过。LambdaRank 查询组已与评测分组一致（批次 × shop_main_cate，ITER-05 / 06），不在本轮范围。

## 2. 方向 A：先验偏移校正（label shift）

**放在哪**：`coldstart/decision.py` 新增函数；`pipeline.run()` 中在**最终的 `P_dec` 确定之后**（主模型校准、新店覆盖、老店模型替换都完成后）、生成 `decision` 之前调用。因为不同商品的阈值不同（主模型 `margin`、老店 `margin_w`、新店 `m_cold`），实现时须为每行记录所用阈值，调整后按各自阈值重新判定。

**算法**（Saerens 等 2002 的 EM，纯后处理、确定性）：

1. 源先验 `π_s`（`label_shift.source_prior`）：
   - `nested`（默认）：嵌套校准集上**校准后**概率的均值（没有分布偏移时 EM 的不动点就是原概率）；
   - `train`：训练标签频率。
   - 嵌套不可用（`nested_predictions` 返回空）时退回 `train`，并在 run_info 记录。
2. 迭代：`π_t ← π_s`；重复 `P' = 行归一化(P ⊙ π_t / π_s)`，`π_t = mean(P')`，直到 `max|Δπ_t| < tol`（1e-6）或 `max_iter`（100）。
3. 收缩（`shrink` = λ）：`π = 归一化(π_s^(1−λ) · π_t^λ)`（几何插值）；最终 `P_adj = 行归一化(P ⊙ π / π_s)`。
4. 分段（`mode`）：`global` = 整批一起估；`segment` = 新店 / 老店商品分别估（新店定义沿用 `no_hist_rows`，测试行用 `test_hist_lag`，`exclude_first_batch=False`），各自的 `π_s` 用嵌套集里对应分段的商品（分段内无嵌套商品时退回全局 `π_s`）。
5. `apply_to_score=true` 时排序分里的期望增益也改用调整后的概率（LambdaRank 部分不变）；默认 false。

**配置键**：`label_shift = {"mode": "none", "source_prior": "nested", "shrink": 1.0, "apply_to_score": false, "max_iter": 100, "tol": 1e-6}`；默认 `mode=none`，行为与现在逐位相同。

**合规**：只用测试批自身的无标签预测（同批，README §7 允许）；不读真值；run_info 记录 `π_s`、`π_t`、迭代次数。

**诊断（validate 记录，审计汇总）**：每个评估单元记录 `π_t` 与真实档位分布的 L1 距离，以及 `π_s` 与真实分布的 L1 距离——回答“估计的本批分布是否比训练分布更接近真相”。真实分布只在 validate 里计算，不进入 `coldstart/`。

## 3. 方向 B：有序档位

**累计二分类**（`ord_bags`，默认 0 = 关闭）：对 4 个阈值各训一个 LightGBM 二分类：`y ≥ C`、`y ≥ B`、`y ≥ A`、`y = S`（特征、参数与主五分类相同，`objective=binary`），每个阈值 `ord_bags` 个种子平均。

- 合成档位概率：先把 4 个累计概率按 `≥C ≥ ≥B ≥ ≥A ≥ =S` 做单调修正（从高阈值往低阈值取累计最大值），再差分得到 P(S)…P(D)，裁到 [0, 1] 并行归一化；
- 种子：`seed + 1000 × (n_bags + n_xgb + n_xgb_rank + j)` 的同类规则，与现有模型种子不冲突。

**变体**：

- `ord_score`：有序概率只混进排序分的期望增益（与 `xgb_score_only` 相同做法：`P_score` = 全部 LightGBM、XGBoost、有序模型概率按个数加权平均），**决策逐位不变**；
- `ord_dec`：有序概率也进决策链路。为避免 ITER-35 的“测试混合与嵌套校准混合不一致”，嵌套预测里也必须混入 1 个有序模型（与 XGBoost 在嵌套里用 1 个的做法一致）；
- `reg_score`（`reg_score_weight`，默认 0）：另训一个 LightGBM 回归，目标为增益（15 / 7 / 3 / 1 / 0），作为排序分的第三部分按百分位混合：`score = (1 − w_r) × 现排序分 + w_r × pct(回归预测)`，本轮固定 `w_r = 0.25`（不在验证集上扫）。决策逐位不变。

## 4. 方向 C：代价敏感直接决策

由代价表得到每档“放行比驳回省多少”：Δ = 驳回代价 − 放行代价 = S **+12**、A **+8**、B **0**、C **−3**、D **−4**。

- `binary`：二分类目标 `Δ > 0`，样本权重 `|Δ|`（B 档权重为 0，不参与训练）；LightGBM（主模型特征与参数，`cs_decision.bags` 个种子，默认 3）；放行当且仅当 p ≥ 阈值；
- `reg`：LightGBM 回归直接预测 Δ（L2 损失，B 档保留，目标 0）；放行当且仅当预测 ≥ 阈值（`reg` 的固定阈值为 0）。这等价于直接估计“期望代价差”，与现有 `decision_gap` 同口径；
- 阈值（`threshold`）：`fixed`（binary 用 0.5，reg 用 0）或 `nested`（在训练集内部的嵌套时间预测上选使总代价最小的阈值，复用 `nested_predictions` 的批次切分；只在训练集内部拟合，不看验证批）；
- 范围（`scope`）：`all` = 替换主模型给出的决策（老店模型启用时，老店商品仍按老店模型）；`cold` = 只替换新店商品（新店定义同方向 A）；
- 排序分逐位不变。

**配置键**：`cs_decision = {"mode": "none", "scope": "all", "threshold": "fixed", "bags": 3}`；默认 `mode=none`。

## 5. 实验矩阵（5 种子，官方环境，`validate.py`，tag 前缀 `ITER40_`）

| tag | 配置 | 回答的问题 |
|---|---|---|
| `ref` | 当前默认 | 基准（应逐值等于 `ITER38_ref`） |
| `ls_global` | A：global，λ=1，nested 先验 | 整批先验校正 |
| `ls_half` | A：global，λ=0.5 | 保守校正 |
| `ls_seg` | A：segment（新店 / 老店分别估），λ=1 | 分段估计 |
| `ls_train` | A：global，λ=1，train 先验 | 源先验口径 |
| `ls_score` | A：global，λ=1，apply_to_score | 校正是否也帮排序 |
| `ord_score` | B：`ord_bags=3`，只进排序分 | 有序概率帮排序吗 |
| `ord_dec` | B：`ord_bags=3`，也进决策（嵌套同步混入） | 有序概率帮决策吗 |
| `reg_score` | B：增益回归，w_r=0.25 | 回归作为排序分第三部分 |
| `cs_bin` | C：binary，all，fixed | 直接决策（分类） |
| `cs_reg` | C：reg，all，fixed | 直接决策（回归期望代价差） |
| `cs_reg_cold` | C：reg，cold，fixed | 只用于新店 |
| `cs_reg_nested` | C：reg，all，nested 阈值 | 阈值口径 |
| `ls_ord` | `ls_global` + `ord_score` | 决策与排序两个正交改动叠加 |

共 14 个。时间紧时第一批：`ref`、`ls_global`、`ls_seg`、`ord_score`、`cs_reg`、`cs_bin`、`ls_ord`；第二批其余 7 个。

## 6. 审计、判定与采用

`experiments/audit_iter40.py`（沿用 ITER-38 写法；**先用替身结果文件自测**：正常 [OK]，改一处 [FAIL]）：

1. `ref` = `ITER38_ref` 逐值相同（除耗时与 run_info）；
2. **只改决策**的配置（`ls_global / ls_half / ls_seg / ls_train / cs_*`）：排序类指标（`ndcg_* / auc_* / per_group`）与 ref 逐值相同；
3. **只改排序**的配置（`ord_score / reg_score`）：决策类指标（`dec_* / allow_rate_* / avg_loss_*`）与 ref 逐值相同，run_info 的主模型校准与阈值也相同；
4. `ls_ord`：排序类指标 = `ord_score`，决策类指标 = `ls_global`（两者正交，结果可事先精确算出）；
5. 判定表：配对五种子（§1.3，下限 0.001）、四个场景折、单项指标（`ndcg_strat / ndcg_cold / dec_sub_warm / dec_sub_cold`）、耗时；方向 A 另列“`π_t` 与真实分布的 L1 / `π_s` 与真实分布的 L1”（各单元均值）；方向 C 另列放行率与 ref 的差。

核对不通过或运行出错：停下，标“需要 Claude 复核”，附完整报错；不要自行改审计或跳过。

**采用规则（预先定好）**：

- 方向内：取判为“有效”且配对 Δ 最大的配置；Δ 相差 < 0.001 时选更简单的（不收缩 / 收缩优先级：λ=1 > 0.5；global > segment；fixed > nested；scope=all > cold；只改一处优先于两处）；
- 跨方向：A 与 C 都只改决策，**不叠加**，取两者中 Δ 更大的一个；B（只改排序）可以与 A 或 C 的胜者叠加，但叠加组合必须**单独再跑一次**并判为有效、且不低于单项最好者才采用（`ls_ord` 已预先覆盖 A + B 的一种组合）；
- **叠加核对（与 ITER-39）**：若 ITER-39 已改了默认，本轮胜出配置必须在新默认上与新 ref 重新配对跑一次，仍有效才采用；
- 没有有效配置：保持默认，结论写进台账和报告（方向 C 的“两条决策路线对比”即使不采用也是报告内容）。

采用前：`time_config.py` 在公开集与“隔两批”目录各跑两次逐字节一致，**公开集单次 ≤ 300 秒**；改默认后 `resource_check.py --runs 1` 与 `selfcheck.sh` 全部通过；`coldstart/` 与 `predict.py` 只用标准库 + 6 个官方库。

## 7. 若采用：提交材料同步

与 ITER-39 方案第 7 节相同：`release/v1.3-final`（若 ITER-39 已占用则 `v1.4-final`）；重新生成 `team_pkg.zip` 与 `submission_public.csv` 并校验、记 MD5；通知 Claude 更新作品说明单、AI 协作记录与报告。

## 8. 日志

按 §5 模板追加 ITER-40 条目；新事实编号接着现有最大编号；总览表加行；`docs/COLD_START_SIGNALS.md` 补“先验偏移”与“两条决策路线”的结论。
