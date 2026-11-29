# 历史实验与缓存生成

本文记录各项基准、官方推理和缓存生成的原始运行步骤。运行命令均以仓库根目录为工作目录。最终模型与提交的复现入口见[项目首页](../README.md)。

示例采用新的目录名。脚本可以读取已有缓存和旧环境目录。使用已有环境执行命令时，请将示例中的缓存路径和 Python 路径指向实际位置。带源代码 SHA-256 校验的旧实验在原提交中续跑。使用当前脚本重做实验时，请指定新的输出目录。

## 实验记录

仓库中的摘要集中在[历史结果索引](results/)。下方命令使用外部工作区中实际生成的缓存和结果。

- [历史基线报告](results/baseline_submission/final_report.md)、[数据完整性](results/baseline_submission/data_integrity.md)、
  [官方格式验证](results/baseline_submission/submission_format.md)和 [Gallery 审计](results/baseline_submission/gallery_audit.md)
- [候选图消融与官方推理报告](results/candidate_ablation/official_only_v1/candidate_ablation_report.md)
- [图聚类消融与重排报告](results/graph_ablation/official_only_v1/graph_ablation_report.md)
- [GPU 环境与模型部署报告](results/gpu_validation/reports/gpu_validation_report.txt)
- [身份识别基准报告](results/identity_benchmark/reports/official_only/identity_benchmark_report.txt)
- [身份识别基准结果](results/identity_benchmark/reports/official_only/identity_benchmark_summary.json)
- [数据集审计汇总](results/identity_benchmark/dataset_audit/official_only/summary.json)
- [全局表征与配对分类](results/embedding_benchmark/embedding_benchmark_report.md)、[身份学习与聚类](results/species_benchmark/species_benchmark_report.md)、[候选覆盖与最终推理](results/release_evaluation/release_report.md)

## 环境

使用 Linux x86-64、Python 3.10、PyTorch 2.5.1 和 CUDA 12.1。由 `environment.yml` 创建基础 Conda 环境后，在项目虚拟环境中安装模型依赖。

```bash
conda env create -f environment.yml
conda activate animalclef
git clone https://github.com/cvg/LightGlue.git third_party/LightGlue
git -C third_party/LightGlue checkout --detach 5a650c444718caffc2669dc0094cde908f42dd73
sed -i 's/^opencv-python$/opencv-python-headless/' third_party/LightGlue/requirements.txt
python -m venv --system-site-packages --without-pip .venv-animalclef
.venv-animalclef/bin/python -m pip install --no-build-isolation -r requirements-models.txt
.venv-animalclef/bin/python -m pip check
```

## 数据与模型

- 准备官方 AnimalCLEF 图像及 `metadata.csv`，在 `configs/benchmark_official.json` 中设置 `dataset_root`。现有 `existing_splits` 指向本次使用的身份划分，复现已报告的得分需要同一套 `seed_7`、`seed_42` 和 `seed_2026` 的 `assignments.csv`。
- 根据 [LightGlue 权重清单](../checkpoints/lightglue/weights.json) 获取对应的 ALIKED、DISK、SuperPoint Open 和匹配器权重。放在 `checkpoints/lightglue/checkpoints/`，使用清单中的 `filename` 保存。基准脚本会验证 SHA-256。
- 身份识别基准会按配置获取并验证 Meta DINOv2 ViT-B/14 权重。SuperPoint Open 的 MIT 实现随代码提供。
- 身份识别基准中 MiewID 为 `disabled`。GPU 验证时生成的局部特征缓存可选。运行所需的图像、身份划分、权重和大型实验缓存均保存在本地。

## 运行基准

```bash
.venv-animalclef/bin/python -B scripts/benchmark_identity.py --config configs/benchmark_official.json
```

默认使用 GPU `0 1 2 3 4`。可用 `--gpus 0` 在单张卡上顺序运行，或用 `--stage` 选择阶段。`with_external` 保留待审核的外部数据来源。本次德州角蜥测试图缺少公开身份标签，结果包含全量图对统计。

## 图聚类消融

图聚类消融需要完整的身份识别基准缓存和原有虚拟环境
`.venv-animalclef`。配置在 `configs/graph_ablation.json`，MiewID 保持禁用。
基准依次回放原始结果、在 Calib 比较配置、冻结参数、评估 Holdout，并输出角蜥无监督检索与聚类。

在项目仓库根目录执行，按实际位置设置以下路径。每次完整复跑使用新的输出目录。

```bash
project=/home/ngui/cv-proj1
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
"$project/.venv-animalclef/bin/python" -B scripts/benchmark_graphs.py \
  --baseline-cache "$project/artifacts/identity_benchmark" \
  --output "$project/artifacts/graph_ablation/official_only_replay" \
  --checkpoints "$project/checkpoints/lightglue" --stage all
```

可按 `baseline`、`calib`、`holdout`、`texas`、`report` 分阶段运行。
`--checkpoints` 指向已下载并验证的 LightGlue 缓存。该选项补算猞猁 Calib
Top-50 中缺失的图对，使用已有 ALIKED/DISK 描述子和 Pascal GPU。省略该选项时，
基准记录配对覆盖率，缺少完整 Calib 候选的方法使用 DINOv2 排序。
在本项目服务器上，设备 0 为通过验证的 TITAN X Pascal。

输出目录包括报告、阶段日志、试验 JSON、冻结配置、Query 预测，以及角蜥邻居和簇成员。
缓存图实验和输出依赖的文件使用 SHA-256 记录。聚类及角蜥实验使用 CPU 缓存。
相同输出目录中的已完成阶段会拒绝重写。

```bash
PYTHONPATH=scripts "$project/.venv-animalclef/bin/python" -B -m unittest discover -s tests -v
```

## 候选图消融 候选实验与官方推理

`configs/candidate_ablation.json` 固定阈值、候选策略和 Calib 保留标准。
使用原有 Python 环境、身份识别基准 完整本地缓存、图聚类消融 冻结配置及匹配补算结果。
阶段完成后保留原产物。需要复跑时指定新的 `--run` 名称。

```bash
project=/home/ngui/cv-proj1
python="$project/.venv-animalclef/bin/python"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
for stage in calib holdout inference report; do
  "$python" -Bu scripts/benchmark_candidates.py --project "$project" --stage "$stage" \
    --gpus 0 1 2 3 4 || break
done
PYTHONPATH=scripts "$python" -B -m unittest discover -s tests -v
```

将 `--gpus` 改为可用 Pascal 设备。官方推理使用训练图库和未标注 Query，只提取候选图对需要的缺失描述子，
并在 `artifacts/candidate_ablation/official_only_v1/inference/` 产生预测、匹配分片和资源摘要。
每个 GPU worker 有独立日志。超时或中断后，用相同配置重跑尚未完成的阶段可继续已保存分片。
先阅读 `candidate_ablation_report.md` 对照实验，再通过 `frozen_config.json` 核对最终参数。


## 基线提交 课程交付与离线验收

原始四列预测位于本地 `artifacts/candidate_ablation/official_only_v1/inference/final_predictions.csv`。
提交版是独立的两列 CSV，按官方数据包内的 `sample_submission.csv` 确定列和行序。
基线提交 只在 CPU 上回放已保存的预测和 Gallery 图，不需要重新提取特征。
若要另外执行 GPU 环境检查，请选用已验证的 Pascal 设备。

在项目仓库根目录执行，`project` 指向已运行 历史实验 的本地项目，
`raw` 内保留官方 ZIP、原始解压的元数据、样例和图像。
每次复跑用新的 `out`。建议通过 Bash 执行，并启用 `pipefail` 保留错误状态。

```bash
set -euo pipefail
project=/home/ngui/cv-proj1
raw=/home/ngui/cv-proj/data/raw
out="$project/artifacts/baseline_submission_replay"
python="$project/.venv-animalclef/bin/python"
mkdir -p "$out"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

"$python" -B scripts/submission_format.py --raw "$raw" \
  --predictions "$project/artifacts/candidate_ablation/official_only_v1/inference/final_predictions.csv" \
  --output "$out/submission"
"$python" -B scripts/audit_predictions.py --project "$project" --raw "$raw" --output "$out"
PYTHONPATH=scripts "$python" -B -m unittest discover -s tests -v 2>&1 | tee "$out/unit_tests.log"
"$python" -B -m pip check 2>&1 | tee "$out/pip_check.log"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 "$python" -B scripts/check_environment.py \
  2>&1 | tee "$out/environment_check.log"
"$python" -B scripts/report_baseline.py --project "$project" --output "$out"
```

检查 `submission/submission.csv`、`submission_format.md`、`audit/review.html` 和 `final_report.md`。
正式验收结果放在本地 `artifacts/baseline_submission/`。可用以下命令备份该次验收，
压缩包包含两份预测、审核报告、日志和固定提交的源码。

```bash
"$python" -B scripts/package_baseline.py --project "$project" \
  --archive /home/ngui/animalclef-2026-backups/animalclef-coursework-backup.zip
```

开发分支保留可复现代码和小型报告。权重、数据集、大型缓存、逐图预测和图像审核页保存在本地。
竞赛线上接受情况与官方隐藏身份的准确性没有在本工程中验证。

## 全局表征实验 首轮性能实验

`embedding benchmark` 基于已保存的 基线提交 文件树。首轮只对官方有标签图片提取 MegaDescriptor，
并在新建身份隔离 Fit 和 Calib 中比较全局编码器、单与多特征配对评分、缺失局部证据处理。
Confirm 留给配置冻结后的评估，历史 Kaggle ARI 仅用于对照。海龟的 MegaDescriptor 数值需
结合 SeaTurtleIDHeads 的预训练重叠风险解读。

复跑使用已有 历史实验 本地缓存和 `.venv-animalclef`。在新输出项目根目录准备
`artifacts/embedding_benchmark/checkpoints/<模型名>/`，从 `configs/embedding_benchmark.json`
中的 Hugging Face revision 下载同一版本的 `config.json`、`README.md` 和
`pytorch_model.bin`。加载器会检查权重长度、SHA-256、模型配置和许可标记。
下例以 Pascal 设备 0 单卡复跑，正式运行可以把 extract 分成 5 个互斥分片。

```bash
set -euo pipefail
project=/home/ngui/cv-proj1
raw=/home/ngui/cv-proj/data/raw
python="$project/.venv-animalclef/bin/python"
embedding_run="$project/artifacts/embedding_benchmark"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0

"$python" -B scripts/identity_splits.py --project "$project" \
  --historical-splits /home/ngui/cv-proj/data/processed/splits_global_v5
for model in T L; do
  for stage in smoke extract merge; do
    "$python" -B scripts/extract_megadescriptor.py "$stage" "$model" --project "$project" --raw "$raw"
  done
done
"$python" -B scripts/benchmark_embeddings.py --project "$project"
"$python" -B scripts/benchmark_embeddings.py --project "$project" --raw-review
```

配对实验使用 `configs/pair_scoring_benchmark.json` 中锁定的 LightGBM CPU wheel。
下载并核对 SHA-256 后，将 wheel 安装到 全局表征实验 专用目录。

```bash
"$python" -B -m pip install --no-index --no-deps --target "$embedding_run/deps" \
  "$embedding_run/deployment/lightgbm-3.3.5-py3-none-manylinux1_x86_64.whl"
PYTHONPATH="$embedding_run/deps" "$python" -B scripts/benchmark_pair_scoring.py --project "$project"
PYTHONPATH=scripts "$python" -B -m unittest discover -s tests -v
```

查看本地 `artifacts/embedding_benchmark/embedding_benchmark_report.md`、`round1/summary.json` 和
`pair_round1/` 中的配对报告。已完成的输出目录采用单独保存，复跑请使用新的本地输出根。

## 物种配对实验 身份学习与图聚类

首轮复用 全局表征实验 的 Fit 和 Calib、MegaDescriptor 与 DINOv2 缓存，以及已计算的局部匹配。
猞猁投影使用 FP32 CUDA，蝾螈和海龟分类器及聚类对照使用 CPU。所有配对模型只用 Fit 拟合。
查看 `artifacts/species_benchmark/species_benchmark_report.md` 和各次运行的 `evaluation.json`。
`configs/baseline_baseline_release_decision.json` 记录保留 基线提交 的决定。Confirm 继续封存。

在带有 `.venv-animalclef` 和 历史实验 本地缓存的项目根目录运行。下例使用一个新的
物种配对实验 输出位置。已有运行目录会触发错误，避免覆盖已保存的实验。聚类脚本读取默认命名的配对运行。

```bash
set -euo pipefail
project=/home/ngui/cv-proj1
species_run="$project/artifacts/species_benchmark"
python="$project/.venv-animalclef/bin/python"
mkdir -p "$species_run"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=2

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  "$python" -Bu scripts/train_lynx_projection.py --project "$project" |& tee "$species_run/lynx_supcon.log"
(
  export PYTHONPATH="$project/artifacts/embedding_benchmark/deps"
  for species in salamander turtle; do
    "$python" -Bu scripts/benchmark_species_scoring.py "$species" --project "$project" |& tee "$species_run/${species}_pairs.log"
  done
  "$python" -Bu scripts/benchmark_clustering.py --project "$project" |& tee "$species_run/graph_ablation.log"
  "$python" -B -m pip check |& tee "$species_run/pip_check_lightgbm.log"
)
PYTHONPATH=scripts "$python" -B -m unittest discover -s tests -v |& tee "$species_run/unit_tests.log"
```

## 最终模型评估 补齐局部证据

最终模型评估 沿用 全局表征实验 的身份隔离 Fit / Calib 和既有全局向量。脚本在五张 Pascal GPU 上只补齐
计划缺失的局部匹配。原有复用输入和新增匹配结果分开存放。每个 worker 每 256 对写独立分片，
可用同一配置续跑。Calib 的拟合及比较必须通过每个局部分支的 100% 候选覆盖检查。
基线提交 原参数只作历史回放。拟合、阈值选择和 Confirm 严格使用各自分区。

```bash
set -euo pipefail
project=/home/ngui/cv-proj1
raw=/home/ngui/cv-proj/data/raw
out="$project/artifacts/release_evaluation"
python="$project/.venv-animalclef/bin/python"
mkdir -p "$out"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=2
"$python" -Bu scripts/complete_local_matches.py development --project "$project" |& tee -a "$out/evidence.log"
export PYTHONPATH="$project/artifacts/embedding_benchmark/deps"
"$python" -Bu scripts/benchmark_release_scoring.py --project "$project" |& tee -a "$out/benchmark.log"
"$python" -Bu scripts/release_pipeline.py freeze --project "$project"
"$python" -Bu scripts/release_pipeline.py confirm --project "$project" |& tee -a "$out/confirm.log"
"$python" -Bu scripts/release_pipeline.py official --project "$project" --raw "$raw" |& tee -a "$out/official.log"
"$python" -B scripts/report_release.py --project "$project"
```

确认阶段只读取已冻结模型，相同冻结的已完成结果会被复用。
本地新版 CSV 和 基线提交 格式核验在 `artifacts/release_evaluation/official/submission/`。
Confirm 未通过的新配置回退到原 基线提交 预测。竞赛提交与 GitHub 推送不属于这些脚本。
