# 项目简介

AnimalCLEF 2026 要求从自然观测照片中辨认动物个体。数据包括欧亚猞猁、火蝾螈、赤蠵龟和德州角蜥。目标是将照片关联到图库中已有的个体，并把图库之外属于同一只动物的照片归为一个新身份。

本项目考察整图特征能否找出候选、局部斑纹和纹理能提供多少身份线索，以及不同物种适合怎样的评分与聚类方法。

# 项目结构

| 目录 | 用途 |
| --- | --- |
| [scripts/](scripts/) · [configs/](configs/) | 识别流程、实验和推理配置 |
| [coursework/](coursework/) | 报告与演示稿的源文件 |
| [artifacts/coursework/](artifacts/coursework/) | 最终报告和可编辑 PPT |
| [docs/](docs/) | 实验结果、模型来源和复现说明 |
| [checkpoints/](checkpoints/) · [third_party/](third_party/) | 模型来源记录和随项目提供的第三方代码 |
| [tests/](tests/) | 程序测试 |

# 方法概述

1. **候选检索。** DINOv2 和 MegaDescriptor 把整张照片编码为向量。余弦相似度用于筛选值得核验的图对。
2. **局部核验。** ALIKED 和 DISK 提取局部特征，LightGlue 建立对应，RANSAC 检查对应点能否由一致的几何变换解释。
3. **图对评分。** 固定融合对校准后的全局和局部证据加权。Logistic Regression 学习特征权重，LightGBM 用树模型结合多种证据。
4. **身份分组。** Average Linkage 按簇间平均距离合并，Chinese Whispers 按加权邻接关系传播标签。分组后关联已有图库身份，或为新个体分配标签。

左右侧变化会遮住猞猁的部分斑纹，蝾螈的黄色斑点在俯视和侧视中也不完全重合。正式方案对猞猁使用多特征 Logistic，对蝾螈保留固定斑点融合，对海龟使用头部纹理和全局表征结合的 LightGBM，对无公开身份标签的角蜥使用局部几何规则。

Gallery 是项目中的已标注参考图库，Query 是待识别和聚类的测试照片，两者都是算法角色。官方提交字段为 `image_id` 和 `cluster`。

# 结果展示

数据覆盖 **4 种动物、13,074 张有标签照片、1,102 个已知个体和 2,409 张官方查询照片**。独立身份验证集（Confirm）的 ARI 只在 Query 上计算。

| 物种 | 固定融合 ARI | 候选方案及 ARI | 提交采用的方案 |
| --- | ---: | --- | --- |
| 欧亚猞猁 | 0.38313 | 多特征 Logistic · 0.55118 | 多特征 Logistic |
| 火蝾螈 | 0.35833 | 斑点 LightGBM · 0.31762 | 固定斑点融合 |
| 赤蠵龟 | 0.61635 | Mega-L 与局部特征 + LightGBM · 0.90144 | Mega-L 与局部特征 + LightGBM |

Confirm 中蝾螈的固定融合评分来自重新拟合的对照。正式推理采用已选定的固定斑点方案。角蜥缺少公开身份真值。海龟评估存在 MegaDescriptor 预训练数据重叠风险，逐图重叠范围未知。

最终提交的 **Public ARI 为 0.51987，Private ARI 为 0.57086**。这是四个物种的赛后汇总评估，不代表正式比赛排名。[Kaggle 原始截图](coursework/paper/figures/kaggle_actual.png)

[技术报告](artifacts/coursework/report.pdf) · [10 页可编辑 PPT](artifacts/coursework/presentation.pptx) · [实验记录](docs/results/README.md)

# 如何复现

从[竞赛数据页](https://www.kaggle.com/competitions/animal-clef-2026/data)获取官方压缩包。数据目录应包含 `animal-clef-2026.zip` 以及解压出的 `metadata.csv` 和 `sample_submission.csv`。按[复现指南](docs/experiments.md)准备 Python 环境，在仓库根目录运行以下命令。

**提交文件验证**

```bash
DATA_DIR='<DATA_DIR>'
SUBMISSION_CSV='<SUBMISSION_CSV>'
python scripts/replay_submission.py verify --raw "$DATA_DIR" --csv "$SUBMISSION_CSV"
```

验证列格式、查询覆盖与样例行序。最终 CSV 随课程压缩包提供。

**最终预测重放**

```bash
PROJECT_CACHE_DIR='<PROJECT_CACHE_DIR>'
FINAL_MODELS_DIR='<FINAL_MODELS_DIR>'
OUTPUT_DIR='<OUTPUT_DIR>'
python scripts/replay_submission.py replay --raw "$DATA_DIR" --project "$PROJECT_CACHE_DIR" \
  --models "$FINAL_MODELS_DIR" --out "$OUTPUT_DIR"
```

输出目录应为尚未创建的目录。重放读取已生成的全局特征、局部匹配记录和单独交付的最终模型参数，输出 `submission/submission.csv`。从原始图片生成特征还需官方图像、上游模型权重和对应计算环境。具体输入及模型来源见[复现指南](docs/experiments.md)。

# 完成说明

本项目由本人独立完成。
