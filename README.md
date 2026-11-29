# AnimalCLEF 2026

本项目从欧亚猞猁、火蝾螈、赤蠵龟和德州角蜥的观测照片中识别个体。用 DINOv2 和 MegaDescriptor 检索候选图对，再用 ALIKED、DISK 和 LightGlue 核验局部纹理及几何关系。通过按物种评分和聚类，将查询连接到已知图库身份或分配给新发现的个体。

最终提交覆盖 2,409 张官方查询，Kaggle 赛后评分为 **Private ARI 0.57086**、**Public ARI 0.51987**。分数汇总四个物种。海龟的 MegaDescriptor 预训练数据可能与竞赛数据重叠。德州角蜥缺少公开个体标签。[成绩记录与评估范围](artifacts/phase9/official_submission_result.json)

## 课程交付

| 文件 | 内容 |
| --- | --- |
| [技术报告 PDF](artifacts/phase9/report.pdf) | 数据分析、方法、实验结果和局限 |
| [可编辑 PPT](artifacts/phase9/presentation.pptx) | 12 页中文汇报及讲稿 |
| [报告源文件](paper/) · [PPT 源文件](presentation/) | LaTeX、图表和演示稿生成入口 |
| [验收记录](artifacts/phase9/acceptance.md) · [交付清单](artifacts/phase9/delivery_manifest.json) | 结果核对、文件清单与哈希 |

## 验证提交与运行测试

在仓库根目录执行。将 `CACHED_PROJECT` 指向已有环境和缓存的本地工作区，`RAW` 指向存放官方 `animal-clef-2026.zip`、解压的 `metadata.csv` 和 `sample_submission.csv` 的目录。课程包中的预测文件也可作为 `CSV`。

```bash
CACHED_PROJECT=/path/to/animalclef-workspace
RAW=/path/to/animalclef-data
CSV="$CACHED_PROJECT/artifacts/phase8/official/submission/submission.csv"
PYTHON="$CACHED_PROJECT/.venv-phase1/bin/python"
export PYTHONPATH="scripts:$CACHED_PROJECT/artifacts/phase6/deps"

"$PYTHON" -B scripts/phase9_infer.py verify --raw "$RAW" --csv "$CSV"
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$PYTHON" -B -m unittest discover -s tests -v
```

验证器检查官方样例行序、查询覆盖和提交文件哈希。环境使用 Python 3.10、PyTorch 2.5.1 和 CUDA 12.1。特征生成在 TITAN X Pascal 上使用 FP32。新环境安装、LightGBM 与缓存生成沿用[实验运行手册](docs/experiments.md#环境)。

## 用本地缓存复现最终推理

将单独交付的 `AnimalCLEF2026_FinalModels.zip` 解压到本地，并把 `FINAL_MODELS` 指向解压出的 `final_models/`。沿用上一节的路径和环境，选择尚未创建的输出目录。缓存完整时可在 CPU 上重放四个物种的预测。

```bash
FINAL_MODELS=/path/to/final_models
OUT=/path/to/new-output
(cd "$FINAL_MODELS" && sha256sum -c SHA256SUMS)
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$PYTHON" -B scripts/phase9_infer.py replay \
  --raw "$RAW" --project "$CACHED_PROJECT" --models "$FINAL_MODELS" --out "$OUT"
cmp "$CSV" "$OUT/submission/submission.csv"
```

## 项目结构

| 目录 | 内容 |
| --- | --- |
| [`scripts/`](scripts/) · [`configs/`](configs/) | 数据审计、特征与匹配、聚类、最终推理和配置 |
| [`tests/`](tests/) | 配对与聚类、缓存覆盖和提交验证测试 |
| [`artifacts/`](artifacts/) | 小型实验报告、验证日志和课程交付文档 |
| [`docs/experiments.md`](docs/experiments.md) | 历史实验说明、环境配置和缓存生成命令 |

数据集、权重、大型特征缓存和逐图预测在 Git 之外保存。数据来自 [AnimalCLEF 2026 官方任务](https://www.imageclef.org/AnimalCLEF2026)及其 [Kaggle 数据页](https://www.kaggle.com/competitions/animal-clef-2026)。模型来源和使用条件见[报告参考文献](paper/references.bib)和[局部模型权重清单](checkpoints/lightglue/weights.json)。
