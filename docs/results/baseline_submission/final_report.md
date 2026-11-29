# AnimalCLEF 2026 课程项目最终报告

## 项目介绍

AnimalCLEF 2026 要求将测试照片按动物个体分簇。项目使用官方四个子集，即欧亚猞猁、火蝾螈、赤蠵龟和德州角蜥。共有 15,483 张照片，其中 13,074 张有训练身份，2,409 张为官方未标注 Query。前三个子集使用已标注训练图像作为图库，角蜥进行无监督发现。 [主办方论文](https://ceur-ws.org/Vol-4283/paper316.pdf)

## 系统架构

DINOv2 ViT-B/14 提供全局 embedding，归一化后按余弦相似度生成有限候选。ALIKED 或 DISK 提取局部关键点和描述子，LightGlue 匹配候选图像，可用匹配置信度、空间覆盖和仿射或单应内点评估局部证据。Logistic 或 Isotonic 在 Fit 的身份配对上拟合，再按物种将全局和局部得分加权融合。候选和阈值由 Calib 决定，Holdout 只做冻结评估。同图库身份的参考图互为锚点，Query 在聚类后按簇内得分选择图库身份，或输出新簇。

| 物种 | 最终配置 |
|---|---|
| 猞猁 | DINOv2 0.50 + ALIKED raw 0.50，Average 0.55，通用 Top-5 |
| 蝾螈 | DINOv2 0.25 + ALIKED spots 0.75，Chinese Whispers 0.80，通用 Top-5、跨视角 Top-2 |
| 海龟 | DINOv2 0.50 + ALIKED raw 0.25 + DISK raw 0.25，Average 0.70，通用 Top-5 |
| 角蜥 | ALIKED raw 1024 + LightGlue + Partial Affine，Average 0.55 |

## 历史实验 实验

- **GPU 环境验证** 在 TITAN X Pascal 上验证 PyTorch 2.5.1+cu121、FP32、FP16、GPU NMS、梯度累积和磁盘缓存。部署了 ALIKED、DISK 和 SuperPoint Open。鉴于 Pascal 的速度和资源结果，默认保持 FP32。 [GPU 环境验证 报告](../gpu_validation/reports/gpu_validation_report.txt)
- **身份识别基准** 审核了 15,483 张图片，提取全部 DINOv2 特征，保存 435,886 条局部匹配记录。比较了三种提取器、几何模式、校准器、区域与聚类方法。三个历史 seed 共用外层身份。 [身份识别基准 报告](../identity_benchmark/reports/official_only/identity_benchmark_report.txt)
- **图聚类消融** 复现了 17 个历史配置，并完成 54 次 Calib 图消融。Mutual KNN 没有稳定优于基线，可靠性门控按前置条件跳过。猞猁 ALIKED 重排使 Known Query Top-1 从 25.86% 到 51.72%，跨侧 Top-1 仍为 12%。角蜥完成全量无监督检索与聚类。 [图聚类消融 报告](../graph_ablation/official_only_v1/graph_ablation_report.md)
- **候选图消融** 蝾螈跨视角候选覆盖从 10/121 到 13/121，但有效正边仍为 2 条。海龟 Top-10 将 Calib ARI 从 0.2427 提高到 0.2632，误合并超出预设上限。猞猁的视角分数归一化未提高跨侧 Top-1。三个聚类配置均保留，随后完成官方推理。 [候选图消融 报告](../candidate_ablation/official_only_v1/candidate_ablation_report.md)

## 最终监督评估

以下指标来自 seed_2026 的本地 Holdout。Precision 和 Recall 由 Mixed Query 的最终簇配对计算，图库不计分。

| 物种 | Mixed ARI | Known / Unknown ARI | AMI | Precision | Recall | False Merge | False Split |
|---|---:|---|---:|---:|---:|---:|---:|
| SalamanderID2025 | 0.5006 | 0.4720 / 0.5155 | 0.5719 | 0.9744 | 0.3393 | 1 | 74 |
| SeaTurtleID2022 | 0.2383 | 0.2117 / 0.2532 | 0.3328 | 0.9452 | 0.1380 | 4 | 431 |
| LynxID2025 | 0.1190 | 0.2084 / 0.0607 | 0.1748 | 0.2202 | 0.0988 | 85 | 219 |

## 官方推理

| 物种 | Query | 预测簇 | Gallery 锚定 | 单例 | 最大簇 |
|---|---:|---:|---:|---:|---:|
| LynxID2025 | 946 | 316 | 78 | 81 | 14 |
| SalamanderID2025 | 689 | 643 | 145 | 609 | 4 |
| SeaTurtleID2022 | 500 | 360 | 1 | 252 | 4 |
| TexasHornedLizards | 274 | 216 | 0 | 180 | 7 |

官方预测覆盖 2,409 张 Query，共 1,535 个预测簇。候选图消融 官方推理用 5 张 Pascal 卡运行 300.7 秒，最高单 worker PyTorch 分配量为 1,132.6 MiB。官方测试身份未公开，结果为模型输出及结构统计。

## 局限与总结

猞猁左右视角仍存在误排和异侧正图库覆盖不足。蝾螈跨视角有效边稀少，3 个原始簇含不同 Gallery 身份，最终标签通过规则分开。海龟的高精度伴随低 Recall 和大量单例。MiewID 权重授权尚未确认，模型继续禁用。官方图像没有可用于本项目的监督真值。

项目完成了全量可复现推理、可审计的图库锚定和正式格式的离线转换。已知身份检索中的局部重排有效。额外候选、Mutual KNN 和猞猁归一化的收益不满足冻结时的采用标准。基线提交 保留原始预测和冻结参数，单独保存提交 CSV 和独立课程材料备份。

## 最终核查

| 项目 | 结论 |
|---|---|
| 2,409 个有效唯一 ID、四物种覆盖、无空值和完全重复文件 | 已通过 |
| 官方样例列、类型、标签命名、编码、覆盖及簇划分保留 | 已通过 |
| 224 个最终 Gallery 标签及 2,409 个预测结果逐行回放 | 已通过 |
| 原始聚类中图库身份一致性 | 未通过，蝾螈存在 3 个多 Gallery 身份的中间簇 |
| 直接锚定达到聚类阈值 | 未通过，有 4 个间接或低直接分数锚定 |
| 历史实验 单元测试、pip check、Pascal GPU smoke | 已通过 |
| 官方身份正确性及 Kaggle 线上接受 | 尚无法验证 |

[提交格式验证](submission_format.md) · [数据完整性](data_integrity.md) · [Gallery 审计](gallery_audit.md) · [单元测试](unit_tests.log) · [环境测试](environment_check.log) · [依赖检查](pip_check.log)
