# 全局表征的来源与使用范围

DINOv2 来自 Meta。MegaDescriptor-T-224 与 MegaDescriptor-L-384 来自 WildlifeDatasets，是 AnimalCLEF 任务页面提供的预训练表征。MegaDescriptor 模型卡的权重条款为 CC BY-NC 4.0，本项目用于非商业课程研究。[DINOv2](https://github.com/facebookresearch/dinov2) · [Mega-T 模型卡](https://huggingface.co/BVRA/MegaDescriptor-T-224) · [Mega-L 模型卡](https://huggingface.co/BVRA/MegaDescriptor-L-384) · [任务说明](https://www.imageclef.org/AnimalCLEF2026)

MegaDescriptor 的训练数据包含 SeaTurtleIDHeads，与 SeaTurtleID2022 存在来源重叠。公开资料缺少逐图清单，无法判断 Confirm 或官方查询中哪些照片或身份曾用于预训练。身份分区约束了项目内的监督拟合，不能排除预训练暴露。实验因此保留基于 DINOv2 的海龟对照。[MegaDescriptor 论文](https://arxiv.org/abs/2311.09118)

公开的竞赛研究在方法上提供了比较背景。DS@GT 将全局检索与局部图对评分结合，M.I.A. 分别处理查询聚类和图库关联。本项目使用官方图像，没有采用其他参赛团队的预测或权重。[DS@GT](https://arxiv.org/abs/2607.16453) · [M.I.A.](https://arxiv.org/abs/2608.02469)
