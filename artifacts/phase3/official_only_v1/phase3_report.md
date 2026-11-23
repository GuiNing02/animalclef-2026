# AnimalCLEF 2026 Phase 3 实验报告

## 协议与基线回放

局部实验使用 seed_2026。Phase 2 的三个 seed 共用外层身份。概率校准沿用已保存的 Fit 参数。候选配置、阈值和重排权重由 Calib 确定，冻结后评估一次 Holdout。图库图片不进入 Query 评分。

从冻结缓存逐张复现了 17 个 Phase 2 配置的 Holdout Query 标签。运行环境为 Python 3.10.4、PyTorch 2.5.1+cu121、NumPy 1.26.4。模型使用 FP32，MiewID 保持禁用。数据来自官方集合。

## 固定阈值消融

| 物种 | 原始 Calib ARI | Mutual KNN 各 k 的 Calib ARI | 可靠性门控 | Mutual KNN + 门控 |
|---|---:|---|---|---|
| LynxID2025 | 0.4166 | 5 → 0.2455、10 → 0.3289、20 → 0.3269 | 跳过 | 跳过 |
| SalamanderID2025 | 0.3223 | 5 → 0.3223、10 → 0.3223、20 → 0.3223 | 跳过 | 跳过 |
| SeaTurtleID2022 | 0.2427 | 5 → 0.2161、10 → 0.2161、20 → 0.2161 | 跳过 | 跳过 |

固定阈值筛选后，没有物种达到可靠性门控的前置条件。保留标准要求 Calib Mixed ARI 至少提高 0.01，Known 和 Unknown 任何一组的 ARI 下降至多 0.02，且改进在至少两个网格设置中出现。

阈值对照包含原阈值及其上下各 0.05 的值。图改动要超过同一物种中重新比较过阈值的原始方法。全部尝试、未通过的设置以及每个配置的图统计保存在 [Calib JSON](calib_trials.json)。

## 按物种冻结的外层结果

| 物种 | 采用配置 | Calib ARI 原始 → 采用 | Holdout Mixed / Known / Unknown ARI 原始 | Holdout Mixed / Known / Unknown ARI 采用 |
|---|---|---|---|---|
| LynxID2025 | best_fusion · average · 0.55 | 0.4166 → 0.4166 | 0.1190 / 0.2084 / 0.0607 | 0.1190 / 0.2084 / 0.0607 |
| SalamanderID2025 | best_fusion · chinese_whispers · 0.80 | 0.3223 → 0.3223 | 0.5006 / 0.4720 / 0.5155 | 0.5006 / 0.4720 / 0.5155 |
| SeaTurtleID2022 | best_ensemble · average · 0.70 | 0.2427 → 0.2427 | 0.2383 / 0.2117 / 0.2532 | 0.2383 / 0.2117 / 0.2532 |

采用的融合器和局部组件

- LynxID2025 使用 0.50 DINOv2 + 0.50 aliked raw cap=1024 affine/logistic。
- SalamanderID2025 使用 0.25 DINOv2 + 0.75 aliked salamander_spots cap=512 affine/isotonic。
- SeaTurtleID2022 使用 0.50 DINOv2 + 0.25 aliked raw cap=1024 none/logistic + 0.25 disk raw cap=1024 none/isotonic。

| 物种和 Query 范围 | AMI | 簇配对 P/R | 抽样配对 ROC-AUC / AP / Brier | 误合并 / 误拆分对 | 簇数 |
|---|---:|---|---|---|---:|
| LynxID2025 mixed_query | 0.1748 | 0.2202 / 0.0988 | 0.5088 / 0.4477 / 0.2750 | 85 / 219 | 59 |
| LynxID2025 known_query | 0.2956 | 0.5152 / 0.1504 | 0.5314 / 0.5899 / 0.2622 | 16 / 96 | 36 |
| LynxID2025 unknown_query | 0.0976 | 0.2000 / 0.0538 | 0.5125 / 0.6266 / 0.2469 | 28 / 123 | 40 |
| SalamanderID2025 mixed_query | 0.5719 | 0.9744 / 0.3393 | 0.6327 / 0.5853 / 0.1550 | 1 / 74 | 119 |
| SalamanderID2025 known_query | 0.5522 | 1.0000 / 0.3208 | 0.6113 / 0.7908 / 0.2398 | 0 / 36 | 34 |
| SalamanderID2025 unknown_query | 0.5758 | 0.9545 / 0.3559 | 0.6148 / 0.5909 / 0.1743 | 1 / 38 | 85 |
| SeaTurtleID2022 mixed_query | 0.3328 | 0.9452 / 0.1380 | 0.5381 / 0.5364 / 0.2693 | 4 / 431 | 216 |
| SeaTurtleID2022 known_query | 0.2839 | 0.9630 / 0.1221 | 0.5503 / 0.6390 / 0.2471 | 1 / 187 | 103 |
| SeaTurtleID2022 unknown_query | 0.3616 | 0.9348 / 0.1498 | 0.4937 / 0.6468 / 0.2488 | 3 / 244 | 113 |

抽样配对列使用两端均为相应 Query 的固定正负样本。Brier 反映该抽样分布。簇配对指标使用该组全部 Query 对。完整 JSON 另列同一抽样集合上的有效边分数、样本数和不可计算的指标。

## 跨视角证据与猞猁 Top-50

- LynxID2025 的 Calib 跨视角候选含 24/58 个潜在正对。
- SalamanderID2025 的 Calib 跨视角候选含 10/121 个潜在正对。

| 方法 | Calib 配对覆盖 | 冻结局部权重 | Holdout Top-1 / Top-5 | 左右跨视角 Holdout Top-1 / Top-5 |
|---|---|---:|---|---|
| DINOv2 | 全部图库候选 | 0.00 | 0.2586 / 0.5690 | 0.1200 / 0.5200 |
| aliked | 242/242 | 0.25 | 0.5172 / 0.7241 | 0.1200 / 0.5200 |
| disk | 242/242 | 0.50 | 0.4828 / 0.7069 | 0.1400 / 0.4600 |

跨视角指标只在左右视角候选内排序。对应 Query 数、正对数和可命中 Query 数均写入 JSON。

## 德州角蜥无监督结果

对 274 张官方图像完成 DINOv2 原图及 ALIKED raw、ventral 检索。每种 ALIKED 裁剪和关键点上限均有 37,401 个唯一图对。没有公开身份标签，监督字段留空。

| 1024 / Partial Affine | Top-10 互选比例 | 邻居置信度中位 | 平均链接阈值 0.55 的簇 / 单例 / 最大簇 |
|---|---:|---:|---|
| raw | 0.5905 | 0.2453 | 216 / 180 / 7 |
| lizard_ventral | 0.5679 | 0.2645 | 214 / 176 / 7 |

上述两种裁剪的 Top-10 平均 Jaccard 为 0.1209。默认浏览配置为 raw ALIKED 1024、Partial Affine、Average 0.55。同时保留全部裁剪、几何和阈值的邻居与簇成员，便于检查主观上合理的近邻及裁剪敏感性。

## 资源、失败实验与复跑

- 基线回放耗时 1.66 秒。Calib 含重排补算共 14.61 秒。Holdout 缓存评估耗时 1.79 秒。角蜥报告耗时 3.26 秒。
- 新增 GPU 峰值分配量 138.77 MiB，来自猞猁 Calib 缺失图对匹配。其余运行使用 CPU 缓存，资源明细见 JSON 和日志。
- 完整失败或跳过设置见 Calib JSON，运行错误见日志。可靠性和额外簇一致性规则未进入推荐配置。
- 后续可优先复核跨视角候选覆盖和角蜥裁剪敏感性。MiewID 需获得授权后再开展。

确定配置与输入哈希见 [冻结配置](frozen_config.json)。完整评分见 [Holdout JSON](holdout_metrics.json) 和 [角蜥 JSON](texas/summary.json)。运行命令见 Phase 3 检出的 README。复跑时使用新的输出目录。
