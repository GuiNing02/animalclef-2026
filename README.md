# AnimalCLEF 2026

本项目从欧亚猞猁、火蝾螈、赤蠵龟和德州角蜥的观测照片中识别个体。用 DINOv2 和 MegaDescriptor 检索候选图对，再用 ALIKED、DISK 和 LightGlue 核验局部纹理及几何关系。通过按物种评分和聚类，将查询连接到已知图库身份或分配给新发现的个体。

最终提交覆盖 2,409 张官方查询，Kaggle 赛后评分为 **Private ARI 0.57086**、**Public ARI 0.51987**。分数汇总四个物种。海龟的 MegaDescriptor 预训练数据可能与竞赛数据重叠。德州角蜥缺少公开个体标签。[成绩记录与评估范围](artifacts/coursework/verification/official_submission_result.json)

## 课程交付

| 文件 | 内容 |
| --- | --- |
| [技术报告 PDF](artifacts/coursework/report.pdf) | 数据分析、方法、实验结果和局限 |
| [可编辑 PPT](artifacts/coursework/presentation.pptx) | 12 页中文汇报及讲稿 |
| [报告源文件](coursework/paper/) · [PPT 源文件](coursework/slides/) | LaTeX、图表和演示稿生成入口 |
| [验收记录](artifacts/coursework/verification/acceptance.md) · [交付清单](artifacts/coursework/verification/delivery_manifest.json) | 结果核对、文件清单与哈希 |

## 验证提交与运行测试

在仓库根目录执行。将 `CACHED_PROJECT` 指向已有环境和缓存的本地工作区，`RAW` 指向存放官方 `animal-clef-2026.zip`、解压的 `metadata.csv` 和 `sample_submission.csv` 的目录。将 `CSV` 指向本地最终提交，`EMBEDDING_CACHE` 指向包含 LightGBM 依赖目录的缓存。

```bash
CACHED_PROJECT=/path/to/animalclef-workspace
RAW=/path/to/animalclef-data
CSV=/path/to/submission.csv
PYTHON=/path/to/animalclef/bin/python
EMBEDDING_CACHE=/path/to/embedding-cache
export PYTHONPATH="scripts:$EMBEDDING_CACHE/deps"

"$PYTHON" -B scripts/replay_submission.py verify --raw "$RAW" --csv "$CSV"
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$PYTHON" -B -m unittest discover -s tests -v
```

验证器检查官方样例行序、查询覆盖和提交文件哈希。环境使用 Python 3.10、PyTorch 2.5.1 和 CUDA 12.1。特征生成在 TITAN X Pascal 上使用 FP32。新环境安装、LightGBM 与缓存生成沿用[实验运行手册](docs/experiments.md#环境)。

## 用本地缓存复现最终推理

将单独交付的 `AnimalCLEF2026_FinalModels.zip` 解压到本地，并把 `FINAL_MODELS` 指向解压出的 `final_models/`。沿用上一节的路径和环境，选择尚未创建的输出目录。缓存完整时可在 CPU 上重放四个物种的预测。

```bash
FINAL_MODELS=/path/to/final_models
OUT=/path/to/new-output
(cd "$FINAL_MODELS" && sha256sum -c SHA256SUMS)
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$PYTHON" -B scripts/replay_submission.py replay \
  --raw "$RAW" --project "$CACHED_PROJECT" --models "$FINAL_MODELS" --out "$OUT"
cmp "$CSV" "$OUT/submission/submission.csv"
```

## 主要代码入口

| 任务 | 入口 |
| --- | --- |
| 数据审计与身份划分 | [dataset_workflow.py](scripts/dataset_workflow.py)、[identity_splits.py](scripts/identity_splits.py) |
| 全局特征与局部匹配 | [global_embeddings.py](scripts/global_embeddings.py)、[extract_megadescriptor.py](scripts/extract_megadescriptor.py)、[local_matching.py](scripts/local_matching.py) |
| 评分比较与局部证据补齐 | [benchmark_release_scoring.py](scripts/benchmark_release_scoring.py)、[complete_local_matches.py](scripts/complete_local_matches.py) |
| 配置冻结与官方推理 | [release_pipeline.py](scripts/release_pipeline.py) |
| 复现、验证与课程打包 | [replay_submission.py](scripts/replay_submission.py)、[package_coursework.py](scripts/package_coursework.py) |

## 项目结构

| 目录 | 用途 |
| --- | --- |
| [最终交付物](artifacts/coursework/) | 直接查看报告和 PPT，验收材料在 verification/ |
| [文档源文件](coursework/) | LaTeX、图表、PPT 生成和课程打包说明 |
| [scripts/](scripts/) · [configs/](configs/) · [tests/](tests/) | 执行、配置和测试识别流程 |
| [历史结果](docs/results/) · [实验手册](docs/experiments.md) | 查阅各项实验的报告、摘要和复现命令 |
| [模型清单](checkpoints/) · [第三方代码](third_party/) · [缓存兼容](compatibility/) | 模型来源、依赖代码和旧缓存读取规则 |

数据集、权重、大型特征缓存和逐图预测在 Git 之外保存。数据来自 [AnimalCLEF 2026 官方任务](https://www.imageclef.org/AnimalCLEF2026)及其 [Kaggle 数据页](https://www.kaggle.com/competitions/animal-clef-2026)。模型来源和使用条件见[报告参考文献](coursework/paper/references.bib)和[局部模型权重清单](checkpoints/lightglue/weights.json)。

脚本可以直接读取已有缓存。旧目录和字段由[兼容清单](compatibility/cache_layout.json)映射，复现时沿用原始文件的 SHA-256。[实验产物说明](artifacts/README.md)记录了仓库中的摘要与历史归档的对应关系。
