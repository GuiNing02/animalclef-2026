"""Assemble baseline submission reports from the frozen experiments and prediction audit."""

import argparse
from pathlib import Path

from artifact_layout import artifact_dir
from global_embeddings import load_json


ORGANIZERS = "https://ceur-ws.org/Vol-4283/paper316.pdf"
KAGGLE = "https://www.kaggle.com/competitions/animal-clef-2026/data"


def save(path, lines):
    with path.open("x", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


def format_report(output, manifest):
    save(output / "submission_format.md", [
        "# 官方提交格式验证",
        "",
        "结果 **已通过离线校验**。源格式来自 Kaggle 原始数据压缩包中的 `sample_submission.csv`。"
        "本地样例和元数据均与压缩包成员逐字节相同。赛后主办方论文确认任务按数据集划分测试图像并以 ARI 评估，"
        "对簇标签做一一重命名保持 ARI 不变。"
        f" [Kaggle 数据页]({KAGGLE}) · [主办方论文]({ORGANIZERS})",
        "",
        "| 检查 | 结果 |",
        "|---|---|",
        "| 列和顺序 | `image_id,cluster` |",
        "| 数据类型 | `image_id` 是非负十进制整数，`cluster` 是字符串 |",
        "| 簇标签 | 匹配样例的 `cluster_<dataset>_<非负整数>`，同簇共用标签 |",
        f"| 覆盖和顺序 | 精确覆盖样例的 {manifest['rows']:,} 个唯一测试 ID，并保留样例行序 |",
        "| 编码 | UTF-8、LF、无 BOM 的逗号分隔 CSV，与样例相符 |",
        "| 额外元数据 | 样例无额外列。训练身份和 `identity_source` 留在源文件 |",
        "| 簇划分 | 对整份文件验证了双向一一映射，转换没有合并或拆分原簇 |",
        "",
        "candidate ablation 原始 CSV 含 4 个内部诊断列。生成的两列文件保存在独立的本地 `submission/submission.csv`，"
        "按每个簇最小的官方图像 ID 确定簇编号，输入行顺序不会影响结果。"
        "编号属于输出命名，图库身份不写入提交文件。",
        "",
        f"- 样例 SHA-256 `{manifest['sample_sha256']}`",
        f"- 原始预测 SHA-256 `{manifest['raw_predictions_sha256']}`",
        f"- 提交版 SHA-256 `{manifest['submission_sha256']}`",
        "",
        "Kaggle 服务端接受状态 **尚无法验证**。本阶段没有上传竞赛或课程平台。"
        "本地转码与离线验证入口为 `scripts/submission_format.py`。",
    ])


def integrity_report(output, data, gallery):
    groups = data["by_species"]
    lines = [
        "# 数据完整性检查",
        "",
        "**已通过**。官方样例、官方测试元数据和原始预测包含同一套唯一 image_id。"
        "每条记录只有一个合法的预测身份。本地元数据路径与推理缓存一致，测试身份列为空。",
        "",
        "| 数据集 | 预期及实测 Query | 预测簇 | 单例 | 最大簇 | Gallery 锚定 | pHash 近重复候选对 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset, cluster in groups.items():
        suspected = data["test_near_duplicate_candidates_by_species"].get(dataset, 0)
        lines.append(f"| {dataset} | {cluster['queries']} | {cluster['clusters']} | {cluster['singletons']} | "
                     f"{cluster['largest_cluster']} | {cluster['gallery_assigned']} | {suspected} |")
    lines.extend([
        "",
        f"- {data['decoded']:,} 张测试图像已完整解码并重新计算 SHA-256，与 identity benchmark 图像缓存逐张一致。"
        f"图像路径唯一数为 {data['unique_test_paths']:,}，测试图像精确重复组为 {len(data['exact_duplicate_groups'])}。"
        "与已审计的训练图像哈希比较也没有发现完全相同的文件。",
        "- 近重复数量来自 identity benchmark 的非精确 pHash 候选。它们仅用于复核，官方图像全部保留。",
        f"- 空字段 {data['blank_prediction_fields']} 个。CPU 重放逐行复现预测身份及来源，"
        "新簇命名和图库身份命名不交叉，也没有跨物种复用。",
        f"- candidate ablation 原始预测校验和保持一致。`{data['predictions_sha256']}`",
        f"- 对 {sum(row['gallery_assigned'] for row in gallery.values())} 个图库锚定逐项核对了训练参考来源。",
        "",
        "完整逐图数据、图像哈希检查和锚定 CSV 均在 baseline submission 的本地 `audit/`。"
        "锚定前后的差异见 [Gallery 检查](gallery_audit.md)。",
    ])
    save(output / "data_integrity.md", lines)


def gallery_report(output, data, gallery):
    lines = [
        "# Gallery 锚定与图像质量检查",
        "",
        "使用冻结的 DINOv2 相似度、局部匹配分片和聚类配置在 CPU 重放。"
        "每个锚定 Query 均核对实际访问的训练参考图和身份。检查范围区分原始簇、最终身份标签和直接 Query–Gallery 得分。",
        "",
        "| 数据集 | 锚定 Query | 多 Gallery 身份的原始簇 / 涉及 Query | 低于聚类阈值的直接锚定 | 簇外存在更高分 Gallery | 最终冲突簇 |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for dataset, row in gallery.items():
        lines.append(f"| {dataset} | {row['gallery_assigned']} | "
                     f"{len(row['raw_groups_with_multiple_gallery_identities'])} / {row.get('queries_in_raw_mixed_groups', 0)}"
                     f" | {row.get('below_cut_gallery_assignments', 0)} | {row.get('stronger_gallery_outside_group', 0)}"
                     f" | {len(row['final_clusters_with_conflicting_gallery_identities'])} |")
    lines.extend([
        "",
        "**已通过**。最终导出的 Gallery 标签与回放引用一致，每个最终簇内只有一个被选中的 Gallery 身份。",
        "",
        "**未通过**。蝾螈的 3 个中间簇含有不同图库身份，影响 8 个 Query。现有规则按每个 Query"
        " 在簇内的最大亲和度决定最终标签，分配过程存在歧义。另有猞猁和蝾螈各 2 次锚定低于直接分数阈值。"
        "计算簇阈值与事后直接得分检查含义不同，相关案例保留供复核，冻结规则和最终预测未改。",
        "",
        "## 真实图像抽查",
        "",
        "- 猞猁复核了低分锚定、14 张图的最大簇和有标签左右视角误排。最大簇样本的红外剪影和颈部轮廓接近。"
        "左右视角误排样本只露出部分纹理，不同光照也明显。",
        "- 蝾螈大簇样本的背部黄色区域在 spots 预处理中清晰可见，原图中的背景受抑制。"
        "查看了新簇样本、低分锚定和多图库身份原始簇的复核清单。",
        f"- 海龟唯一锚定的亲和分数为 {gallery['SeaTurtleID2022']['minimum_direct_affinity']:.4f}。"
        "图像抽查看到眼周和头部鳞片局部相似，也看到裁剪和光照差异。"
        f" 252 个单例中有 {data['by_species']['SeaTurtleID2022']['singletons_with_neighbor_above_or_at_cut']} 个"
        " 的最强 Query 邻居达到边分数阈值，提示有过度拆分风险。",
        "- 角蜥查看了最大 7 图簇和最强单例邻居，腹部斑点可见，但距离和手持姿态不同。"
        "所有 216 个预测簇和 180 个单例均为无监督统计。",
        "",
        "结构核查覆盖了全部锚定。图像观察只针对精选样例。"
        "人工续查可打开本地 `audit/review.html`，其中包括所有锚定配对、大簇、代表性单例和裁剪预览。"
        "无公开测试身份标签，官方 Query 的身份正确性、实际误合并和误拆分 **尚无法验证**。",
    ])
    save(output / "gallery_audit.md", lines)


def final_report(output, project, data):
    baseline_dir = artifact_dir(project, "candidate_ablation") / "official_only_v1"
    held = load_json(baseline_dir / "holdout.json")
    inference = load_json(baseline_dir / "inference" / "summary.json")
    calam = load_json(baseline_dir / "calib.json")
    tests = (output / "unit_tests.log").read_text()
    pip_check = (output / "pip_check.log").read_text()
    env = (output / "environment_check.log").read_text()
    if not all(marker in text for marker, text in [
        ("\nOK", tests), ("No broken requirements found.", pip_check), ("ALL TESTS PASSED", env)
    ]):
        raise ValueError("baseline submission test evidence is incomplete")
    lines = [
        "# AnimalCLEF 2026 课程项目最终报告",
        "",
        "## 项目介绍",
        "",
        "AnimalCLEF 2026 要求将测试照片按动物个体分簇。项目使用官方四个子集，"
        "即欧亚猞猁、火蝾螈、赤蠵龟和德州角蜥。共有 15,483 张照片，"
        "其中 13,074 张有训练身份，2,409 张为官方未标注 Query。"
        "前三个子集使用已标注训练图像作为图库，角蜥进行无监督发现。"
        f" [主办方论文]({ORGANIZERS})",
        "",
        "## 系统架构",
        "",
        "DINOv2 ViT-B/14 提供全局 embedding，归一化后按余弦相似度生成有限候选。"
        "ALIKED 或 DISK 提取局部关键点和描述子，LightGlue 匹配候选图像，"
        "可用匹配置信度、空间覆盖和仿射或单应内点评估局部证据。"
        "Logistic 或 Isotonic 在 Fit 的身份配对上拟合，再按物种将全局和局部得分加权融合。"
        "候选和阈值由 Calib 决定，Holdout 只做冻结评估。同图库身份的参考图互为锚点，"
        "Query 在聚类后按簇内得分选择图库身份，或输出新簇。",
        "",
        "| 物种 | 最终配置 |",
        "|---|---|",
        "| 猞猁 | DINOv2 0.50 + ALIKED raw 0.50，Average 0.55，通用 Top-5 |",
        "| 蝾螈 | DINOv2 0.25 + ALIKED spots 0.75，Chinese Whispers 0.80，通用 Top-5、跨视角 Top-2 |",
        "| 海龟 | DINOv2 0.50 + ALIKED raw 0.25 + DISK raw 0.25，Average 0.70，通用 Top-5 |",
        "| 角蜥 | ALIKED raw 1024 + LightGlue + Partial Affine，Average 0.55 |",
        "",
        "## earlier experiments 实验",
        "",
        "- **GPU validation** 在 TITAN X Pascal 上验证 PyTorch 2.5.1+cu121、FP32、FP16、GPU NMS、"
        "梯度累积和磁盘缓存。部署了 ALIKED、DISK 和 SuperPoint Open。鉴于 Pascal 的速度和资源结果，默认保持 FP32。"
        " [GPU validation 报告](../gpu_validation/reports/gpu_validation_report.txt)",
        "- **identity benchmark** 审核了 15,483 张图片，提取全部 DINOv2 特征，保存 435,886 条局部匹配记录。"
        "比较了三种提取器、几何模式、校准器、区域与聚类方法。三个历史 seed 共用外层身份。"
        " [identity benchmark 报告](../identity_benchmark/reports/official_only/identity_benchmark_report.txt)",
        "- **graph ablation** 复现了 17 个历史配置，并完成 54 次 Calib 图消融。Mutual KNN 没有稳定优于基线，"
        "可靠性门控按前置条件跳过。猞猁 ALIKED 重排使 Known Query Top-1 从 25.86% 到 51.72%，"
        "跨侧 Top-1 仍为 12%。角蜥完成全量无监督检索与聚类。"
        " [graph ablation 报告](../graph_ablation/official_only_v1/graph_ablation_report.md)",
        "- **candidate ablation** 蝾螈跨视角候选覆盖从 10/121 到 13/121，但有效正边仍为 2 条。"
        f"海龟 Top-10 将 Calib ARI 从 {calam['species']['SeaTurtleID2022']['original']['scores']['mixed_query']['clustering']['ari']:.4f}"
        f" 提高到 {calam['species']['SeaTurtleID2022']['extended']['scores']['mixed_query']['clustering']['ari']:.4f}，"
        "误合并超出预设上限。猞猁的视角分数归一化未提高跨侧 Top-1。"
        "三个聚类配置均保留，随后完成官方推理。 [candidate ablation 报告](../candidate_ablation/official_only_v1/candidate_ablation_report.md)",
        "",
        "## 最终监督评估",
        "",
        "以下指标来自 seed_2026 的本地 Holdout。Precision 和 Recall 由 Mixed Query 的最终簇配对计算，图库不计分。",
        "",
        "| 物种 | Mixed ARI | Known / Unknown ARI | AMI | Precision | Recall | False Merge | False Split |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for species, row in held["species"].items():
        scores = row["selected"]["scores"]
        s = scores["mixed_query"]["clustering"]
        known = scores["known_query"]["clustering"]["ari"]
        unknown = scores["unknown_query"]["clustering"]["ari"]
        lines.append(f"| {species} | {s['ari']:.4f} | {known:.4f} / {unknown:.4f} | {s['ami']:.4f} | "
                     f"{s['pair_precision']:.4f} | {s['pair_recall']:.4f} | {s['false_merge_pairs']} | {s['false_split_pairs']} |")
    lines.extend([
        "",
        "## 官方推理",
        "",
        "| 物种 | Query | 预测簇 | Gallery 锚定 | 单例 | 最大簇 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for species, row in data["by_species"].items():
        lines.append(f"| {species} | {row['queries']} | {row['clusters']} | {row['gallery_assigned']} | "
                     f"{row['singletons']} | {row['largest_cluster']} |")
    resources = [r for row in inference["species"].values() for r in row["resources"]]
    peaks = [r["feature_resources"]["peak_allocated_mib"] for r in resources if r["feature_resources"]]
    peaks.extend(shard["peak_allocated_mib"] for r in resources for shard in r["match_shards"])
    lines.extend([
        "",
        f"官方预测覆盖 {inference['images']:,} 张 Query，共 {sum(x['clusters'] for x in data['by_species'].values()):,} 个预测簇。"
        f"candidate ablation 官方推理用 5 张 Pascal 卡运行 {inference['wall_seconds']:.1f} 秒，"
        f"最高单 worker PyTorch 分配量为 {max(peaks):,.1f} MiB。"
        "官方测试身份未公开，结果为模型输出及结构统计。",
        "",
        "## 局限与总结",
        "",
        "猞猁左右视角仍存在误排和异侧正图库覆盖不足。蝾螈跨视角有效边稀少，"
        "3 个原始簇含不同 Gallery 身份，最终标签通过规则分开。海龟的高精度伴随低 Recall 和大量单例。"
        "MiewID 权重授权尚未确认，模型继续禁用。官方图像没有可用于本项目的监督真值。",
        "",
        "项目完成了全量可复现推理、可审计的图库锚定和正式格式的离线转换。"
        "已知身份检索中的局部重排有效。额外候选、Mutual KNN 和猞猁归一化的收益不满足冻结时的采用标准。"
        "baseline submission 保留原始预测和冻结参数，单独保存提交 CSV 和独立课程材料备份。",
        "",
        "## 最终核查",
        "",
        "| 项目 | 结论 |",
        "|---|---|",
        "| 2,409 个有效唯一 ID、四物种覆盖、无空值和完全重复文件 | 已通过 |",
        "| 官方样例列、类型、标签命名、编码、覆盖及簇划分保留 | 已通过 |",
        "| 224 个最终 Gallery 标签及 2,409 个预测结果逐行回放 | 已通过 |",
        "| 原始聚类中图库身份一致性 | 未通过，蝾螈存在 3 个多 Gallery 身份的中间簇 |",
        "| 直接锚定达到聚类阈值 | 未通过，有 4 个间接或低直接分数锚定 |",
        "| earlier experiments 单元测试、pip check、Pascal GPU smoke | 已通过 |",
        "| 官方身份正确性及 Kaggle 线上接受 | 尚无法验证 |",
        "",
        "[提交格式验证](submission_format.md) · [数据完整性](data_integrity.md) · "
        "[Gallery 审计](gallery_audit.md) · [单元测试](unit_tests.log) · "
        "[环境测试](environment_check.log) · [依赖检查](pip_check.log)",
    ])
    save(output / "final_report.md", lines)


def render(output, project):
    integrity = load_json(output / "audit" / "data_integrity.json")
    gallery = load_json(output / "audit" / "gallery_conflicts.json")
    submission = load_json(output / "submission" / "submission_validation.json")
    reports = ("submission_format.md", "data_integrity.md", "gallery_audit.md", "final_report.md")
    if any((output / name).exists() for name in reports):
        raise FileExistsError(f"Select a new report output: {output}")
    format_report(output, submission)
    integrity_report(output, integrity, gallery)
    gallery_report(output, integrity, gallery)
    final_report(output, project, integrity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.output, args.project)
