# ITER-41 方案：让近邻特征只作用于新店商品

> 状态：方案，待 Codex 实现与执行（issue 见 PR 说明）。起草：Claude，2026-12-03。
> 时间：初赛 12-09 截止，**12-07 之后不再改默认**。本轮是 ITER-39 的收尾轮：**配置与采用规则在跑之前全部定死，一轮定胜负，看到结果后不追加配置。**

## 1. 依据

ITER-39 里两个配置呈现同一个规律：**新店排序稳定变好，但综合分被老店拖平**。

| ITER-39 配置 | 综合 Δ | 新店 NDCG | 分层 NDCG | 新店决策 | 四个场景折 |
|---|---:|---:|---:|---:|---|
| `s2s_mix_oof`（相似店铺，OOF 窗口） | +0.000478（3/5） | **+0.002682（5/5）** | +0.000525（3/5） | +0.001365（3/5） | public 两折为负，hidden B05 +0.007 |
| `st_hist`（同类店铺历史，新增列） | −0.000141（2/5） | **+0.007753（4/5）** | −0.002289（2/5） | −0.000456（3/5） | public 两折为正，hidden B04 −0.006 |

分层 NDCG 里大多数是老店商品。思路是不再改特征本身，而是**让这些特征只影响新店商品**。先例：ITER-17 只在 LambdaRank 里把新店的价格数值置空，+0.0030（5/5）。

**风险（写进报告也要写）**：两个配置的综合差都在噪声内，“新店变好”是看过结果后挑出的规律。所以本轮只做一次、配置预先定好；若没有配置过线，就把“新店信号存在但被老店扰动抵消”作为结论，不再追加。

## 2. 特征集（沿用 ITER-39 的实现，不改特征本身）

| 代号 | 特征组与开关 |
|---|---|
| `F_s` | `shop_knn`，`s2s_vec=mix`、`s2s_k=20`、`s2s_output=mean`、`s2s_scope=all`、`knn_mode=oof`（= ITER-39 `s2s_mix_oof`） |
| `F_t` | `shop_type`，`st_variant=hist`、`st_key=k2`、`st_min_shops=3`、`st_hist_mode=cols`（= ITER-39 `st_hist`） |
| `F_st` | 两组都加（`knn_mode=oof` 只影响 `shop_knn`） |

“新店商品”一律沿用 `features.no_hist_rows` 的定义（训练行用 `train_hist_lag`、`exclude_first_batch=True`；测试行用 `test_hist_lag`、`exclude_first_batch=False`），与 ITER-17 的 `rank_cold_price_mode=mask_new` 相同。

## 3. 四种做法（Codex 实现，全部默认关闭）

### R：只进排序模型，老店商品置空（照搬 ITER-17）

- 新开关 `rank_extra_cold_only`（默认 `false`）：为 `true` 时，`rank_inputs()` 里 `rank_extra_groups` 带来的列，对**非新店商品**（训练、测试两侧）置为 NaN，新店商品保留数值；
- 五分类模型、期望增益、决策全部逐位不变（审计核对）；
- 用现有的 `mask_tr / mask_te`（与新店价格置空同一掩码）。

### S：新店专用的期望增益

- 新开关 `cold_score_overrides`（默认 `{}`，写法同现有 `cold_decision_overrides`）：非空时，用“当前配置 + 覆盖项”再训一组五分类模型，只用它的概率替换**新店测试商品**在 `P_score`（期望增益那一半）里的那几行；LambdaRank 部分、老店商品的分数、所有决策逐位不变；
- 覆盖项固定为：`feature_groups` = 默认组 + 对应特征集、对应开关、`n_bags=3`、`xgb_bags=0`（控制耗时；不在验证集上调）；
- 只在测试集有新店商品时训练；run_info 记录 `n_cold`。

### SD：S + 新店决策也用同一组特征

- 在 S 之上再设现有的 `cold_decision_overrides`（同一特征集，`n_bags=3`，自带嵌套校准）；老店决策不变。

### M：主模型加特征，老店商品置空

- `F_s` 用现有的 `s2s_scope=cold`（ITER-39 只在 `knn_mode=time` 下试过，本轮配 `oof`）；
- `F_t` 新开关 `st_scope`（默认 `all`）：`cold` 时非新店商品的 `st_*` 列置 NaN（训练、测试两侧）。

另加一个**直接组合** `C_st`：`F_st` 进主模型、所有商品都有值（ITER-39 的组合 `s2s_st` 用的是更差的子版本，这个组合没跑过）。

**审计需要的记录**（`experiments/validate.py`）：新增 `--record-score-digest`，在 run_info 里记录**老店商品**（`~no_hist_rows`，测试口径）`score` 列的 SHA-256；与现有 `--record-proba-digest`（五档概率指纹）一起用于核对“只动新店”。

## 4. 实验矩阵（5 种子，官方环境，tag 前缀 `ITER41_`）

| tag | 做法 | 特征集 | 第一批 |
|---|---|---|---|
| `ref` | 当前默认（应逐值等于 `ITER38_ref`） | — | ✓ |
| `R_st` | R | F_st | ✓ |
| `S_st` | S | F_st | ✓ |
| `SD_st` | SD | F_st | ✓ |
| `M_st` | M | F_st | ✓ |
| `C_st` | 直接组合 | F_st | ✓ |
| `R_s` | R | F_s | |
| `R_t` | R | F_t | |
| `S_s` | S | F_s | |
| `S_t` | S | F_t | |
| `M_s` | M | F_s | |
| `M_t` | M | F_t | |

共 12 个。第一批 6 个先出审计和判定表，可以先提交中间结果。所有配置都加 `--record-proba-digest --record-score-digest`。

## 5. 审计与判定

`experiments/audit_iter41.py`（沿用 ITER-39 写法，**先用替身结果文件自测**：正常 [OK]，改一处 [FAIL]）：

1. `ref` = `ITER38_ref` 逐值相同（除耗时与 run_info）；
2. `R_*`：五档概率指纹、决策类指标（`dec_* / allow_rate_* / avg_loss_*`）、主模型校准与阈值与 ref 逐值相同；
3. `S_*`：决策类指标与五档概率指纹与 ref 逐值相同；**老店商品的分数指纹与 ref 相同**；
4. `SD_st`：排序类指标（`ndcg_* / auc_* / per_group`）与 `S_st` 逐值相同；
5. 所有候选的 hidden 单元：老店决策模型的 run_info 与 ref 相同；
6. 判定表：配对五种子（§1.3，下限 0.001）、四个场景折、单项指标（`ndcg_strat / ndcg_cold / dec_sub_warm / dec_sub_cold`）、耗时。

核对不通过或运行出错：停下，标“需要 Claude 复核”，附完整报错；不要自行改审计或跳过。

**采用规则（预先定好）**：

- 取判为“有效”（配对 Δ ≥ max(2σ/√5, 0.001)、五种子同向、hidden 不退步）且 Δ 最大的配置；
- Δ 相差 < 0.001 时选更简单的：不加模型的（R、M、C）优先于加模型的（S 加一组、SD 加两组）；单个特征集优先于 F_st；
- **采用前**：`time_config.py` 在公开集与“隔两批”目录各跑两次逐字节一致，**在空闲机器上公开集单次 ≤ 300 秒**（S / SD 多训模型，必须实测）；改默认后 `resource_check.py --runs 1` 与 `selfcheck.sh` 全部通过；
- 没有有效配置：保持 v1.2，本轮不再追加配置；结论写进台账与 `docs/COLD_START_SIGNALS.md`。

## 6. 若采用：提交材料同步（12-07 前完成）

1. 新建 `release/v1.3-final`（不推 tag），`release/v1.2-final` 保留；
2. 用 v1.3 重新生成 `O1_提交材料_20261129/技术交付/team_pkg.zip`（只含 `predict.py`、`coldstart/`、README.txt，无 `__pycache__`）与 `submission_public.csv`，跑 `validate_submission.py`，记录 MD5；
3. 通知 Claude 更新作品说明单、AI 协作记录与报告中的数字。

## 7. 日志

按 §5 模板追加 ITER-41 条目；新事实编号接着现有最大编号（当前到 F149）；总览表加行。
