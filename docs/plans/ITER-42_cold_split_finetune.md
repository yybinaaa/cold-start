# ITER-42 方案：新店 / 老店分开训练、先全量训练再用新店微调

> 状态：方案，待 Codex 实现与执行（issue 见 PR 说明）。起草：Claude，2026-12-03，方向由队员提出。
> 时间：初赛 12-09 截止。**本轮是最后一轮模型实验**：结果最好在 **12-05** 前出来，之后不论结果如何都停止实验、转写报告；**12-07 之后不再改默认**。配置与采用规则在跑之前定死，看到结果后不追加配置。

## 1. 依据

队员的问题：新店与老店分开训练？或者老店数据多，先拿全部数据训一版，再用新店数据微调？

已做过的相关尝试：老店单独决策模型（ITER-30，已采用）；新店单独决策模型（ITER-35）与新店单独打分（ITER-41），但都用**全部**训练行、只换特征；新店 LambdaRank 权重（ITER-26，持平）。**从未做过**：只用新店样本训练、全量训练后用新店样本继续训练（微调）、五分类里加大新店样本权重、按新店 / 老店分别校准。

训练集里的新店商品（上架时店铺无历史，`no_hist_rows`，滞后 0）：

| 批次 | 商品 | 新店商品 | 占比 |
|---|---:|---:|---:|
| B01 | 4,469 | 4,469 | 100%（观测起点，多数不是真新店，**一律不算新店样本**） |
| B02 | 4,565 | 2,207 | 48% |
| B03 | 3,584 | 1,096 | 31% |
| B04 | 3,061 | 745 | 24% |
| B05 | 4,321 | 1,020 | 24% |

- 新店样本少：终评（B01–B05 训练）约 5,000 件；验证折里最少约 2,200 件（hidden·B04）。
- 档位分布差异大（B02–B05）：新店 D 38.0%、S 5.5%；老店 D 11.7%、S 4.8%。新店更两极。

预期：ITER-41 显示近邻特征与档位的关系主要从老店学到，**完全分开训练大概率变差**（作对照）；微调与只调输出层是更合理的中间路线；整体预期提升小。

## 2. 共同定义

- **新店样本 / 新店商品**：训练行 = `no_hist_rows(train, aux, train_hist_lag, exclude_first_batch=True)`（B01 不算）；测试行 = `no_hist_rows(test, aux, test_hist_lag, exclude_first_batch=False)`；嵌套预测里沿用现有 `_nested_cold` 的口径。
- 所有新开关默认关闭，默认行为逐位不变。
- 凡是改变新店决策的做法，**都必须在嵌套预测里按同样方式重做**（与 ITER-35 的 `cold_decision_overrides` 一样经 `_decision_proba` 走完整嵌套校准），否则测试与校准不一致（ITER-35 的教训）。

## 3. 四种做法（Codex 实现）

### W：训练时加大新店样本权重

- 新开关 `cold_sample_weight`（默认 1.0）：主五分类（含嵌套预测）中新店训练样本的权重乘以该值；LambdaRank、XGBoost、老店模型不变；
- 影响新店与老店的概率、排序与决策（单一模型）。

### CAL：按新店 / 老店分别校准（只调输出层）

- 新开关 `calib.segment_by`（默认 `"fulfillment"`，即现状）：`"cold"` = 校准分组改为 新店 / 老店；`"cold_fulfillment"` = 新店 / 老店 × 合作模式（组内嵌套样本不足时沿用现有回退规则）；
- 只改决策用的校准概率；排序分逐位不变（审计核对）。

### SEP：只用新店样本训练的模型（对照）

- 在现有 `cold_score_overrides`（ITER-41）与 `cold_decision_overrides`（ITER-35）里新增可覆盖键 `train_rows`（默认 `"all"`）：`"cold"` = 该覆盖模型只用新店训练样本训练（嵌套预测里也只用嵌套训练窗口中的新店样本）；
- 覆盖项固定：`train_rows=cold`、`n_bags=3`、`xgb_bags=0`，特征与主模型相同。

### FT：先全量训练，再用新店样本继续训练（微调）

- 新开关 `cold_finetune`（默认 `{"rounds": 0}` 关闭），可作为 `cold_score_overrides` / `cold_decision_overrides` 的覆盖键：
  - 第一步：按现有参数训练五分类（`base="all"`：全部训练行；`base="warm"`：只用老店样本，B01 计入老店侧）；
  - 第二步：以第一步的模型为起点（LightGBM `init_model`），**只用新店训练样本**继续训练 `rounds` 棵树，学习率 = `gbdt.learning_rate × lr_scale`；
  - 固定参数（不在验证集上调）：`rounds=100`、`lr_scale=0.5`；
  - 种子沿用该袋的种子，逐字节确定；
  - 嵌套预测里按同样两步、只用嵌套训练窗口中的样本。
- 用微调后的模型给**新店测试商品**出概率：只进新店的期望增益（经 `cold_score_overrides`）或同时进新店决策（再经 `cold_decision_overrides`）。

## 4. 实验矩阵（5 种子，官方环境，tag 前缀 `ITER42_`）

| tag | 做法 | 设置 | 第一批 |
|---|---|---|---|
| `ref` | 当前默认（应逐值等于 `ITER38_ref`） | — | ✓ |
| `W2` | W | `cold_sample_weight=2` | ✓ |
| `CAL_c` | CAL | `calib.segment_by=cold` | ✓ |
| `FT_s` | FT | `base=all`，只进新店期望增益 | ✓ |
| `FT_sd` | FT | `base=all`，新店期望增益 + 新店决策 | ✓ |
| `SEP_sd` | SEP | 新店期望增益 + 新店决策（对照） | ✓ |
| `W3` | W | `cold_sample_weight=3` | |
| `CAL_cf` | CAL | `calib.segment_by=cold_fulfillment` | |
| `FT_sd_warm` | FT | `base=warm`，新店期望增益 + 新店决策 | |
| `SEP_s` | SEP | 只进新店期望增益 | |

共 10 个；第一批 6 个先出审计和判定表，可以先提交中间结果。全部加 `--record-proba-digest --record-score-digest`。

## 5. 审计与判定

`experiments/audit_iter42.py`（沿用 ITER-41 写法，**先用替身结果文件自测**）：

1. `ref` = `ITER38_ref` 逐值相同（除耗时与 run_info）；
2. `CAL_*`：排序类指标（`ndcg_* / auc_* / per_group`）与 ref 逐值相同；
3. `FT_s`、`SEP_s`：决策类指标与五档概率指纹与 ref 相同；老店商品的分数指纹与 ref 相同；
4. `FT_sd`、`SEP_sd`、`FT_sd_warm`：老店商品的分数指纹与 ref 相同；`FT_sd` 的排序类指标与 `FT_s` 相同、`SEP_sd` 与 `SEP_s` 相同；
5. 所有候选的 hidden 单元：老店决策模型的 run_info 与 ref 相同（W 除外：W 改了主模型，老店决策模型不受影响，仍应相同）；
6. 判定表：配对五种子（§1.3，下限 0.001）、四个场景折、单项指标（`ndcg_strat / ndcg_cold / dec_sub_warm / dec_sub_cold`）、耗时；另列每个单元的新店训练样本数。

核对不通过或运行出错：停下，标“需要 Claude 复核”，附完整报错；不要自行改审计或跳过。

**采用规则（预先定好）**：

- 取判为“有效”（配对 Δ ≥ max(2σ/√5, 0.001)、五种子同向、hidden 不退步）且 Δ 最大的配置；
- Δ 相差 < 0.001 时选更简单的：CAL > W > FT > SEP；只改排序 / 只改决策优先于两者都改；
- 采用前：`time_config.py` 在公开集与“隔两批”目录各跑两次逐字节一致，**在空闲机器上公开集单次 ≤ 300 秒**；改默认后 `resource_check.py --runs 1` 与 `selfcheck.sh` 全部通过；
- 没有有效配置：保持 v1.2，**模型实验到此结束**，结论写进台账与 `docs/COLD_START_SIGNALS.md`。

## 6. 若采用：提交材料同步（12-07 前完成）

同 ITER-41 方案第 6 节：`release/v1.3-final`；重新生成 `team_pkg.zip` 与 `submission_public.csv` 并校验、记 MD5；通知 Claude 更新作品说明单、AI 协作记录与报告。

## 7. 日志

按 §5 模板追加 ITER-42 条目；新事实编号接着现有最大编号；总览表加行。
