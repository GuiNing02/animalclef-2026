# AnimalCLEF 2026

AnimalCLEF 2026 的全局特征、局部匹配和身份聚类基准。已在 NVIDIA TITAN X Pascal 上验证，默认使用 FP32。

- [Phase 1 模型部署报告](artifacts/phase1/reports/phase1_report.txt)
- [Phase 2 实验报告](artifacts/phase2/reports/official_only/phase2_report.txt)
- [Phase 2 结构化结果](artifacts/phase2/reports/official_only/phase2_summary.json)
- [数据集审计汇总](artifacts/phase2/dataset_audit/official_only/summary.json)

## 环境

使用 Linux x86-64、Python 3.10、PyTorch 2.5.1 和 CUDA 12.1。由 `environment.yml` 创建基础 Conda 环境后，在项目虚拟环境中安装 Phase 1 依赖。

```bash
conda env create -f environment.yml
conda activate animalclef
git clone https://github.com/cvg/LightGlue.git third_party/LightGlue
git -C third_party/LightGlue checkout --detach 5a650c444718caffc2669dc0094cde908f42dd73
sed -i 's/^opencv-python$/opencv-python-headless/' third_party/LightGlue/requirements.txt
python -m venv --system-site-packages --without-pip .venv-phase1
.venv-phase1/bin/python -m pip install --no-build-isolation -r requirements-phase1.txt
.venv-phase1/bin/python -m pip check
```

## 数据与模型

- 准备官方 AnimalCLEF 图像及 `metadata.csv`，在 `configs/phase2/official_only.json` 中设置 `dataset_root`。现有 `existing_splits` 指向本次使用的身份划分，复现已报告的得分需要同一套 `seed_7`、`seed_42` 和 `seed_2026` 的 `assignments.csv`。
- 根据 [LightGlue 权重清单](checkpoints/lightglue/weights.json) 获取对应的 ALIKED、DISK、SuperPoint Open 和匹配器权重。放在 `checkpoints/lightglue/checkpoints/`，使用清单中的 `filename` 保存。基准脚本会验证 SHA-256。
- Phase 2 会按配置获取并验证 Meta DINOv2 ViT-B/14 权重。SuperPoint Open 的 MIT 实现随代码提供。
- Phase 2 中 MiewID 为 `disabled`。旧 Phase 1 局部特征缓存可选。运行所需的图像、身份划分、权重和大型实验缓存均保存在本地。

## 运行基准

```bash
.venv-phase1/bin/python -B scripts/phase2_benchmark.py --config configs/phase2/official_only.json
```

默认使用 GPU `0 1 2 3 4`。可用 `--gpus 0` 在单张卡上顺序运行，或用 `--stage` 选择阶段。`with_external` 保留待审核的外部数据来源。本次德州角蜥测试图缺少公开身份标签，结果包含全量图对统计。
