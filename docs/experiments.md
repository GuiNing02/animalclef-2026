# 复现指南

## 数据与依赖

从[竞赛数据页](https://www.kaggle.com/competitions/animal-clef-2026/data)下载官方数据。提交验证和预测重放都读取原始 `animal-clef-2026.zip`、解压出的 `metadata.csv` 与 `sample_submission.csv`。从原始图像提取特征时，数据目录还须包含解压后的图像。

验证和重放可使用 Python 3.10 的 CPU 环境。以下命令在仓库根目录运行。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-replay.txt
```

## 验证提交与重放预测

提交验证检查 `image_id`、`cluster`、所有官方查询的覆盖及样例行序。它不读取特征和模型。参数中的路径以实际文件代替。

```bash
DATA_DIR='<DATA_DIR>'
SUBMISSION_CSV='<SUBMISSION_CSV>'
python scripts/replay_submission.py verify --raw "$DATA_DIR" --csv "$SUBMISSION_CSV"
```

预测重放需要单独交付的 `AnimalCLEF2026_FinalModels.zip` 和已有特征。模型注册表记录物种配置、学习后的配对参数、参考图库以及候选图对。重放读取与送评结果对应的特征和匹配记录，重新计算个体分组。它不包含模型训练或原始图像特征提取。

| 输入 | 已有工作区中的内容 |
| --- | --- |
| DINOv2 表征 | 有标签图和官方查询的索引及归一化特征 |
| MegaDescriptor-T/L 表征 | 有标签图的特征和与官方查询对应的特征 |
| 局部匹配 | 最终方案使用的猞猁和海龟匹配记录、蝾螈斑点区域记录与角蜥全图对记录 |
| 模型包 | `final_models/` 中的注册表、候选表、校准参数及海龟评分模型 |

```bash
PROJECT_CACHE_DIR='<PROJECT_CACHE_DIR>'
FINAL_MODELS_DIR='<FINAL_MODELS_DIR>'
OUTPUT_DIR='<OUTPUT_DIR>'
python scripts/replay_submission.py replay --raw "$DATA_DIR" --project "$PROJECT_CACHE_DIR" \
  --models "$FINAL_MODELS_DIR" --out "$OUTPUT_DIR"
```

`FINAL_MODELS_DIR` 指向解压后的 `final_models/`，`OUTPUT_DIR` 应尚未创建。生成的提交位于输出目录下的 `submission/submission.csv`。仓库提供代码、配置和实验摘要，所需的完整特征及匹配记录另存。

## 实验设置与特征来源

- **样本划分。** Fit 用于模型拟合，Calib 用于选择评分和聚类配置，Confirm 用于独立验证。已识别的重复图像组件与其身份留在同一分区。早期 Holdout 与最终 Confirm 属于不同协议。
- **从原图生成特征。** 需要官方图像、采用同一身份划分，以及可运行模型提取器的环境。`environment.yml` 和 `requirements-models.txt` 提供模型运行依赖，实验配置中的数据和划分位置应设为当前工作区。身份检索由 `scripts/benchmark_identity.py` 组织，MegaDescriptor 特征由 `scripts/extract_megadescriptor.py` 生成。最终候选及计算过的局部对应见模型包。
- **模型来源。** DINOv2 与 LightGlue 源代码按上游许可使用。ALIKED 和 DISK 的权重使用条件以发布者为准。MegaDescriptor 权重为 CC BY-NC 4.0，海龟评估存在预训练数据重叠风险。[DINOv2](https://github.com/facebookresearch/dinov2) · [Mega-T](https://huggingface.co/BVRA/MegaDescriptor-T-224) · [Mega-L](https://huggingface.co/BVRA/MegaDescriptor-L-384) · [ALIKED](https://github.com/Shiaoming/ALIKED) · [DISK](https://github.com/cvlab-epfl/disk) · [LightGlue](https://github.com/cvg/LightGlue)

各问题的实验设置与结果见[实验记录](results/README.md)。
