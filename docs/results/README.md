# 实验记录

按研究问题组织不同协议的实验。采用同一分区的结果可以横向比较。历史基线、Calib、独立 Confirm 和 Kaggle 测试各有用途，分数分别报告。

| 研究问题 | 实验记录 |
| --- | --- |
| 局部匹配的数值稳定性 | [单图对精度对照](gpu_validation/reports/gpu_validation_report.txt) |
| 数据分布、特征和局部几何的影响 | [身份识别基准](identity_benchmark/reports/official_only/identity_benchmark_report.txt) |
| 图约束与邻域重排 | [图聚类消融](graph_ablation/official_only_v1/graph_ablation_report.md) |
| 候选覆盖与跨视角检索 | [候选集对照](candidate_ablation/official_only_v1/candidate_ablation_report.md) |
| 基线聚类和预测的结构 | [基线结果](baseline_submission/final_report.md) · [图像与身份锚定审计](baseline_submission/gallery_audit.md) |
| 全局表征、配对评分与预训练来源 | [编码器对照](embedding_benchmark/embedding_benchmark_report.md) · [模型来源与许可](embedding_benchmark/deployment/source_review.md) |
| 按物种比较鉴别线索与聚类规则 | [猞猁投影、蝾螈配对与海龟对照](species_benchmark/species_benchmark_report.md) |
| 覆盖诊断、模型选择及独立验证 | [最终方案评估](release_evaluation/release_report.md) |

[复现指南](../experiments.md) · [技术报告](../../artifacts/coursework/report.pdf)
