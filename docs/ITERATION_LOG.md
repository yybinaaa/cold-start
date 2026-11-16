# 迭代日志 · O1 新品冷启动

> 本文件是项目的**唯一实验台账**：每一次改代码、改配置、跑实验，都要在这里留下可复现的记录。
> 写法遵循 §1 的约定；新迭代复制 §5 的模板追加到 §4 末尾，并在 §2 总览表加一行。

---

## 1. 约定

### 1.1 编号与流程

| 对象 | 规则 | 示例 |
|---|---|---|
| 迭代编号 | `ITER-XX`，两位数字递增 | `ITER-01` |
| Issue | 标题以迭代编号开头，写清目标、步骤、验收标准 | `ITER-01 官方环境复现 + 消融矩阵` |
| 分支 | `iter-XX/<英文短描述>` | `iter-01/lgbm-ablation` |
| 实验 tag | `ITERXX_<简述>`，即结果文件名 | `ITER01_abl_no_text` |
| 结果文件 | `experiments/results/<tag>.json`，**随 PR 一起提交** | |
| PR | 标题同 issue；正文写 `Closes #<issue>`；合并前必须已更新本日志 | |

一次迭代 = 一个 issue → 一个分支 → 一个 PR。PR 里的代码改动、结果 JSON 和本日志条目必须互相对得上。

### 1.2 验证协议（固定不变；要改协议必须单独开一次迭代）

- 入口：`python3 experiments/validate.py --tag <tag> [--set k=v ...] [--drop-groups g1,g2]`
- 验证批：`B04`、`B05` 两折。
- 两种场景，模拟两个榜：

| 场景 | 训练集 | 测试集 | 测试样本的店铺历史 | 对应 |
|---|---|---|---|---|
| `public` | `listing_batch < Bv` | `Bv` | 取 `Bv` 行（上架前一刻） | 公开榜：B01–B05 → B06 |
| `hidden` | `listing_batch ≤ Bv-2`（跳过一批） | `Bv` | 取 `Bv-1` 行（再旧一批） | 隐藏榜：B01–B05 → B07，沙箱里 B07 的店铺历史只到 B05 末 |

- 两种场景下 `category_trend` 都截到 `batch ≤ Bv`；冷启动池 = 店铺不在该折训练集里的商品。
- 评分直接调用根目录 `evaluate.py` 的函数，与官方口径逐项一致（已用地板和类目先验复现 README 参考分，见 ITER-00）。
- **主指标**：`combined_total = 0.3 × public 均值 + 0.7 × hidden 均值`，权重与两榜一致。
- **辅助指标**：分层 NDCG、冷启动池 NDCG、决策增量、原始决策分、S+A 的 AUC（全体 / 新店）。

### 1.3 怎样算"有提升"

- 只有 2 折，噪声不小。单个实验 `|Δcombined| < 噪声带` 时记为"持平"，不下结论。噪声带由 ITER-01 的换种子实验确定，确定前暂按 **0.01** 处理。
- 提升需同时满足：① `combined_total` 超出噪声带；② `hidden` 场景不退步（隐藏榜权重 0.7，且只跑一次）。
- 只有满足条件的改动才能写进 `coldstart/config.py` 的默认值；改默认值要在条目里写明"进入默认：是"。
- 决策阈值（`decision_margin`）等直接在验证批上扫出来的参数容易过拟合，只能作为诊断。要改默认值，必须两折、两种场景方向一致。

### 1.4 每条记录必须写

后端（`lightgbm` / `sklearn`）和库版本（结果 JSON 里有）、git commit、完整命令、相对基准的差值、结论，以及被证伪的假设（没有就写"无"）。

---

## 2. 总览表

基准 = 当前默认配置的同后端结果。Δ 相对本迭代基准计算。

| 迭代 | 日期 | 实验 tag | 改动 | backend | public | hidden | combined | Δ | 进入默认 |
|---|---|---|---|---|---:|---:|---:|---:|---|
| ITER-00 | 2026-11-16 | ITER00_ref_floor | 参照：单字段地板（仅 public·B05） | – | +0.0615 | – | – | – | – |
| ITER-00 | 2026-11-16 | ITER00_ref_cate_prior | 参照：类目先验 = baseline.py（仅 public·B05） | – | +0.0222 | – | – | – | – |
| ITER-00 | 2026-11-16 | **ITER00_full** | 全部 8 个特征组，五分类 GBDT + 期望代价决策 | sklearn | +0.2807 | +0.2440 | **+0.2550** | 基准 | 是（初版默认） |
| ITER-00 | 2026-11-16 | ITER00_abl_no_shop_hist | 去掉店铺历史 | sklearn | +0.2709 | +0.2229 | +0.2373 | −0.0177 | – |
| ITER-00 | 2026-11-16 | ITER00_abl_no_text | 去掉属性文本 | sklearn | +0.3143 | +0.2439 | +0.2650 | +0.0100 | 否（见条目） |
| ITER-00 | 2026-11-16 | ITER00_abl_train_lag1 | 训练样本店铺历史滞后 1 批 | sklearn | +0.2818 | +0.2386 | +0.2516 | −0.0034 | 否 |
| ITER-00 | 2026-11-16 | ITER00_abl_coldmask30 | 随机抹掉 30% 训练样本的店铺历史 | sklearn | +0.2945 | +0.2350 | +0.2528 | −0.0022 | 否 |

---

## 3. 已确认的事实 / 被证伪的假设

按发现顺序追加，注明出处。后续迭代默认这些结论成立，推翻时要另起一行说明。

| # | 类型 | 内容 | 出处 |
|---|---|---|---|
| F1 | 事实 | `supplier_id` 与 `shop_id` 严格一一对应（每个供应商只有 1 家店），新店商品的供应商在训练集里出现率为 **0%**（各折、公开集都是）。 | ITER-00 |
| H1 | **被证伪** | 假设"新店可以借用同一供应商在老店的历史"。由 F1 直接证伪，供应商维度不提供任何冷启动先验。 | ITER-00 |
| F2 | 事实 | 缺失是强信号：有属性（等价于全托管）S+A 占 27.8%、D 占 0.7%；半托管 S+A 3.5%、D 59.6%；自运营 S+A 8.0%、D 50.7%。价格缺失只在全托管内部有区分度（S+A 30.6% → 23.9%）。 | ITER-00 |
| F3 | 事实 | 各折新店占比：public B04 24.3%、B05 23.6%；hidden B04 33.5%、B05 28.7%；公开集 22.0%。hidden 场景的新店比例偏高于真实隐藏集的 22.6%。 | ITER-00 |
| F4 | 事实 | hidden·B04 的训练集只有 B01–B02（9,034 行），分数系统性偏低，结论以 B05 为主、B04 为辅。 | ITER-00 |
| F5 | 事实 | sklearn 后端多线程与单线程输出逐位一致；`predict.py` 单线程跑公开集约 16 秒、峰值内存 228MB（2 核开发机）。 | ITER-00 |

---

## 4. 迭代记录

### ITER-00 · 验证框架与初版流水线

- **日期**：2026-11-16
- **执行**：Claude
- **Issue / 分支**：#1 / `iter-00/validation-framework`
- **环境**：Python 3.13.18、numpy 2.5.3、pandas 3.0.5、scipy 1.18.1、scikit-learn 1.9.1。**没有 lightgbm**，所有模型结果均为 `sklearn` 后端，和官方环境不一致，需要 ITER-01 在官方版本下重跑。

**目标**

1. 搭一个与官方口径一致、能模拟公开榜和隐藏榜两种情形的时间切分验证框架。
2. 搭一条防穿越的特征 / 模型 / 决策流水线，`predict.py` 和验证脚本共用同一份代码和配置。
3. 得到第一组基准分和粗粒度消融。

**改动**

| 文件 | 内容 |
|---|---|
| `coldstart/data.py` | 所有表按字符串读入；`join_shop_hist`（取 `batch = Bk - lag` 行，断言不越过上架批次）、`join_cat_trend`（demand 只用 `≤ Bk`，supply 用本批） |
| `coldstart/features.py` | 8 个特征组（见 `config.FEATURE_GROUPS`）；目标编码与文本概率在训练集上做 5 折 OOF；**不对 `shop_id` / `supplier_id` 做目标编码** |
| `coldstart/model.py` | 五分类 GBDT，lightgbm 优先、sklearn HistGB 兜底；固定种子、单线程；训练集全缺失的列自动剔除 |
| `coldstart/decision.py` | `score = E[gain]/15`；放行当且仅当 `E[驳回代价] − E[放行代价] ≥ margin`（默认 0） |
| `coldstart/config.py` | 默认配置（predict 与验证共用） |
| `predict.py` | 改为调用流水线；导入数值库前把线程数固定为 1 |
| `experiments/validate.py` | 时间切分验证 + 官方口径评分 + 结果 JSON |
| `experiments/summarize.py` | 多个实验相对基准的对比表 |
| `experiments/selfcheck.sh` | 提交前自检：链路、确定性、格式、耗时、Python 3.9 语法、禁用导入 |
| `experiments/run_iter01.sh` | ITER-01 的实验矩阵 |

**口径校验**（public·B05，与 README §6 参考值对照）

| 方法 | 本框架 | README | 一致 |
|---|---:|---:|---|
| 单字段地板：总分 / NDCG 部分 / 原始决策分 | +0.0615 / +0.1024 / +0.5072 | +0.062 / +0.102 / +0.507 | ✅ |
| 类目先验（baseline.py）：总分 / NDCG 部分 / 原始决策分 | +0.0222 / +0.0370 / +0.3595 | +0.022 / +0.037 / +0.360 | ✅ |
| `predict.py` 经官方 `make_local_datadir.py` + `evaluate.py` 打分 | +0.3263 | 与 validate.py 的 public·B05 相同 | ✅ |

**命令**

```bash
python3 experiments/validate.py --tag ITER00_ref_floor --method floor --folds B05 --scenarios public
python3 experiments/validate.py --tag ITER00_ref_cate_prior --method cate_prior --folds B05 --scenarios public
python3 experiments/validate.py --tag ITER00_full
python3 experiments/validate.py --tag ITER00_abl_no_shop_hist --drop-groups shop_hist
python3 experiments/validate.py --tag ITER00_abl_no_text --drop-groups attr_text
python3 experiments/validate.py --tag ITER00_abl_train_lag1 --set train_hist_lag=1
python3 experiments/validate.py --tag ITER00_abl_coldmask30 --set cold_mask_frac=0.3
bash experiments/selfcheck.sh
```

**结果：ITER00_full 分折明细**（sklearn）

| 场景·折 | 训练行数 | 总分 | 分层 NDCG | 冷启动 NDCG | 决策增量 | 原始决策分 | 放行率 | AUC(S+A) 全体 / 新店 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| public·B04 | 12,618 | +0.2351 | +0.3282 | +0.4890 | +0.0473 | +0.5681 | 0.50 | 0.780 / 0.874 |
| public·B05 | 15,679 | +0.3263 | +0.4368 | +0.4678 | +0.1513 | +0.5818 | 0.50 | 0.792 / 0.890 |
| hidden·B04 | 9,034 | +0.2117 | +0.3216 | +0.4774 | +0.0000 | +0.4977 | 0.44 | 0.765 / 0.857 |
| hidden·B05 | 12,618 | +0.2763 | +0.3817 | +0.5066 | +0.0807 | +0.5470 | 0.50 | 0.778 / 0.885 |

作为参照：官方练习基线 LightGBM 的客观分是 B05 0.284（样本内，偏乐观）、公开 0.282、隐藏 0.258。本流水线在样本外的 public·B05 上是 0.326。

**结果：消融**（sklearn，相对 ITER00_full 的 combined +0.2550）

| 实验 | Δcombined | hidden 决策增量 | hidden 冷启动 NDCG | 解读 |
|---|---:|---:|---:|---|
| 去掉店铺历史 | −0.0177 | +0.0403 → +0.0058 | +0.4920 → +0.4861 | 店铺历史有用，主要作用在决策侧 |
| 去掉属性文本 | +0.0100 | +0.0403 → +0.0520 | +0.4920 → **+0.4624** | 文本明显帮助新店排序，但拉低了决策分（public 决策增量 +0.099 → +0.181） |
| 训练历史滞后 1 批 | −0.0034 | +0.0367 | +0.4880 | 持平 |
| 抹掉 30% 历史 | −0.0022 | +0.0396 | +0.4961 | 持平 |

**结论**

1. 框架可用：口径与官方一致，链路、确定性、耗时、内存都达标。
2. **决策分是波动最大、提升空间也最大的一项**：各折决策增量从 0 到 0.15 不等，排序侧相对稳定。
3. 文本特征"排序有益、决策有害"。待验证的假设是：训练集的文本概率来自 5 折 OOF（每次只用 80% 数据拟合），测试集的文本概率来自全量拟合，两者的置信度分布不一致，GBDT 学到的是 OOF 分布，到测试集上概率被推偏，期望代价决策随之失准。暂不去掉文本，因为它对新店排序（占 NDCG 部分的 20%）帮助明显。
4. 店铺历史滞后对齐、随机抹历史在 sklearn 后端下都在噪声范围内，留待 lightgbm 后端和噪声带确定后再判断。

**被证伪的假设**：H1（借供应商历史，见 §3）。

**下一步** → ITER-01：在官方版本环境用 lightgbm 后端重建基线，估噪声带，跑完整消融矩阵和决策阈值诊断。

---

### ITER-01 · 官方环境复现 + 噪声带 + 消融矩阵（待执行）

- **执行**：Codex
- **Issue**：#2
- 记录按 §5 模板填写。

---

## 5. 条目模板

````markdown
### ITER-XX · <一句话标题>

- **日期**：YYYY-MM-DD
- **执行**：<人 / Claude / Codex>
- **Issue / 分支 / PR**：#<n> / `iter-XX/<desc>` / #<n>
- **环境**：python / numpy / pandas / scipy / sklearn / lightgbm 版本；backend
- **git commit**：<short sha>

**目标 / 假设**
- 要验证什么，预期结果是什么，依据是什么。

**改动**
| 文件 | 内容 |
|---|---|

**命令**
```bash
# 能直接复制重跑的完整命令
```

**结果**（相对基准 <tag>，combined = <值>）
| 实验 tag | Δcombined | public | hidden | hidden 决策增量 | hidden 冷启动 | 备注 |
|---|---:|---:|---:|---:|---:|---|

**结论**
1. 是否超出噪声带，是否满足 §1.3 的提升条件。
2. 机制解释（为什么有效 / 无效）。

**进入默认**：是 / 否（理由）
**被证伪的假设**：<无 / 内容，同时追加到 §3>
**下一步**：<下一迭代要做什么>
````
