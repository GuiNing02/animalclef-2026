"""Render candidate ablation and inference results from saved manifests."""

from global_embeddings import load_json
from candidate_graph import LYNX, SALAMANDER, TURTLE, components


def summarize(trial):
    return trial["scores"]["mixed_query"]["clustering"]


def ari_triplet(trial):
    return " / ".join(f"{trial['scores'][scope]['clustering']['ari']:.4f}"
                      for scope in ("mixed_query", "known_query", "unknown_query"))


def graph_row(label, baseline, candidate, group):
    a, b = summarize(baseline), summarize(candidate)
    ga, gb = baseline["graph"], candidate["graph"]
    v0, v1 = ga[group], gb[group]
    return (
        f"| {label} | {v0['local_candidate_positive_pairs']}/{v0['possible_positive_pairs']} → "
        f"{v1['local_candidate_positive_pairs']}/{v1['possible_positive_pairs']} | {v0['positive_pairs_at_cut']} → {v1['positive_pairs_at_cut']}"
        f" | {ga['active_edges_at_cut']} → {gb['active_edges_at_cut']} | {a['ari']:.4f} → {b['ari']:.4f}"
        f" | {a['ami']:.4f} → {b['ami']:.4f} | {a['false_merge_pairs']} → {b['false_merge_pairs']}"
        f" | {a['false_split_pairs']} → {b['false_split_pairs']} |"
    )


def report(run):
    target = run.target
    frozen = run.frozen()
    calib = load_json(target / "calib.json")
    final = load_json(target / "holdout.json")
    deploy = load_json(target / "inference" / "summary.json")
    old = load_json(run.graph_run_dir / "holdout_metrics.json")
    sal = calib["species"][SALAMANDER]
    sea = calib["species"][TURTLE]
    disk = sal["disk_control"]
    cross_base, cross_trial = frozen["config"]["cross_view_top_k"]
    sea_base, sea_trial = frozen["config"]["turtle_top_k"]
    sal_edges = sal["extended"]["graph"]["top_side"]["local_candidate_positive_pairs"]
    sal_base_edges = sal["original"]["graph"]["top_side"]["local_candidate_positive_pairs"]
    sal_active = sal["extended"]["graph"]["top_side"]["positive_pairs_at_cut"]
    sal_active_base = sal["original"]["graph"]["top_side"]["positive_pairs_at_cut"]
    lines = [
        "# AnimalCLEF 2026 candidate ablation 项目报告",
        "",
        "GPU validation 验证了 Pascal 上的 FP32 模型。identity benchmark 建立 DINOv2 与局部特征基线，"
        "graph ablation 在冻结图上验证了聚类方法和已知身份检索。candidate ablation 只比较候选范围与视角分数归一化。"
        "模型及数据来自现有授权配置，MiewID 保持禁用。",
        "",
        "## 实验协议",
        "",
        f"使用 seed_{frozen['config']['seed']} 的 Fit、Calib、Holdout。三个历史 seed 共享外层身份。"
        "Fit 用于原有校准和 DISK 对照的同参数拟合，也用于猞猁视角统计。"
        "Calib 决定是否采用改动。冻结后，Holdout 每个物种只评估原基线和最终选择。"
        "官方未标注图像在 Holdout 评估后推理，独立于实验评分。",
        "",
        "## A 和 B 的候选扩展",
        "",
        "| Calib 对照 | 局部候选正对 | 过阈值正边 | 全图过阈值边 | ARI | AMI | 误合并对 | 误拆分对 |",
        "|---|---|---|---|---|---|---|---|",
        graph_row(f"蝾螈 ALIKED spots，跨视角 {cross_base} → {cross_trial}", sal["original"], sal["extended"], "top_side"),
        graph_row(f"蝾螈 DISK spots，跨视角 {cross_base} → {cross_trial}", disk["original"], disk["extended"], "top_side"),
        graph_row(f"海龟 ALIKED + DISK，通用 {sea_base} → {sea_trial}", sea["original"], sea["extended"], "all"),
        "",
        "蝾螈正边列只统计俯视与侧视，海龟列统计所有视角。图库相互锚定不计入全图过阈值边。"
        "两种蝾螈提取器均使用 512 点、仿射、Isotonic、DINOv2 权重 0.25 和 Chinese Whispers 0.80。"
        f"ALIKED 额外覆盖 {sal_edges - sal_base_edges} 个跨视角正对，过阈值正边从 {sal_active_base} 变为 {sal_active}。"
        f"选择跨视角 Top-{cross_trial if sal['accepted'] else cross_base}。",
        "",
    ]
    old_sea, new_sea = summarize(sea["original"]), summarize(sea["extended"])
    guards = frozen["config"]["acceptance"]
    lines.extend([
        f"海龟图库检索继续取 Top-5。簇配对 Precision 从 {old_sea['pair_precision']:.4f} 变为 "
        f"{new_sea['pair_precision']:.4f}，Recall 从 {old_sea['pair_recall']:.4f} 变为 "
        f"{new_sea['pair_recall']:.4f}。误合并变化 {new_sea['false_merge_pairs'] - old_sea['false_merge_pairs']:+d} 对，"
        f"预设上限为增加 {guards['max_extra_false_merges']} 对。选择通用 Top-{sea_trial if sea['accepted'] else sea_base}。"
        "新图对完全用现有描述子，扩展只补算缺失分数。",
        "",
        "| Calib 局部方法 | 新入图候选 | 复用已匹配图对 | 新匹配图对 |",
        "|---|---:|---:|---:|",
    ])
    matches = [*sal["resources"], *disk["resources"], *sea["resources"]]
    for resource, dataset in zip(matches, ("蝾螈", "蝾螈", "海龟", "海龟")):
        added = resource["match"]["completed"] if resource["match"] else 0
        lines.append(f"| {dataset} {resource['method']} | {resource['new_graph_edges']} | "
                     f"{resource['reused_pair_stats']} | {added} |")
    lines.extend([
        "",
        "## C 的跨侧诊断",
        "",
        "对 DINOv2 余弦和局部校准分数分别做视角条件中位数与 IQR 对齐。"
        "统计量只来自 Fit 的标签负对，使用同侧参照并设定最小 IQR。"
        "重排权重沿用 graph ablation。Calib 中两种方法的跨侧 Top-1 和 Top-5 均持平，维持原分数。",
        "",
        "| 方法 | Calib 跨侧 Top-1 原始 → 归一化 | Holdout Known Top-1 / Top-5 | Holdout 跨侧 Top-1 / Top-5 |",
        "|---|---|---|---|",
    ])
    dino = old["lynx_top50"]["dino"]
    lines.append(f"| DINOv2 | — | {dino['all_known']['top1']:.2%} / {dino['all_known']['top5']:.2%}"
                 f" | {dino['cross_left_right']['top1']:.2%} / {dino['cross_left_right']['top5']:.2%} |")
    for method, values in final["lynx_top50"].items():
        example = calib["species"][LYNX][method]
        before = example["baseline"]["cross_left_right"]["top1"]
        after = example["experimental"]["cross_left_right"]["top1"] if example["experimental"] else None
        after_text = f"{after:.2%}" if after is not None else "—"
        row = values["selected"]
        lines.append(f"| {method} | {before:.2%} → {after_text} | "
                     f"{row['all_known']['top1']:.2%} / {row['all_known']['top5']:.2%} | "
                     f"{row['cross_left_right']['top1']:.2%} / {row['cross_left_right']['top5']:.2%} |")
    lines.extend([
        "",
        "| Holdout 跨侧方法 | Top-1 命中 | 正对已入候选但排序失败 | 有图库正对但被 Top-50 遗漏 | 无跨侧图库正对 |",
        "|---|---:|---:|---:|---:|",
    ])
    for method, item in final["lynx_top50"].items():
        count = item["diagnostic"]["query_outcomes"]
        lines.append(f"| {method} | {count['hit_at_one']} | {count['positive_ranked_lower']} | "
                     f"{count['positive_outside_top50']} | {count['no_cross_view_gallery_positive']} |")
    lines.extend([
        "",
        "ALIKED 的跨侧正、负对仿射内点中位数同为 4。DISK 分别为 5 与 6，"
        "表明内点数本身难以区分这批跨侧图对。完整诊断包含命中与误排的示例、图像 ID、排名及匹配统计。",
        "",
        "## identity benchmark、graph ablation 与最终 Holdout",
        "",
        "| 物种 | identity benchmark Mixed ARI | graph ablation Mixed ARI | candidate ablation Mixed / Known / Unknown ARI | candidate ablation 推荐配置 |",
        "|---|---:|---:|---|---|",
    ])
    strategy_labels = {"average": "Average", "complete": "Complete", "chinese_whispers": "Chinese Whispers"}
    for species in (LYNX, SALAMANDER, TURTLE):
        chosen = final["species"][species]
        setting = frozen["species"][species]
        case = setting["graph_case"]
        old_metrics = load_json(run.cache.root / run.cache.metrics_root(species) / "metrics.json")
        historical = old_metrics["runs"][old_metrics["selected_by_threshold_validation"]]
        benchmark_ari = historical["scores"]["mixed_query"]["ari"]
        graph_ari = summarize(chosen["graph_baseline"])["ari"]
        _, choices = run.cache.baseline_choices(species)
        global_weight, local = components(choices, case["model"])
        names = [f"{global_weight:.2f} DINOv2"]
        names.extend(f"{weight:.2f} {choice['method'].upper()} {choice['variant']} {choice['keypoint_cap']}"
                     for choice, weight in local)
        generic_top = frozen["config"]["turtle_top_k"][int(species == TURTLE and setting["extend_candidates"])]
        candidate = f"通用 Top-{generic_top}"
        if species == SALAMANDER:
            candidate += f"，跨视角 Top-{frozen['config']['cross_view_top_k'][int(setting['extend_candidates'])]}"
        config = " + ".join(names) + f"，{strategy_labels[case['clustering']]} {case['threshold']:.2f}，{candidate}"
        lines.append(f"| {species} | {benchmark_ari:.4f} | {graph_ari:.4f} | "
                     f"{ari_triplet(chosen['selected'])} | {config} |")
    lines.extend([
        "",
        "| 最终 Mixed Query | AMI | 配对 Precision | 配对 Recall | 误合并 / 误拆分 |",
        "|---|---:|---:|---:|---|",
    ])
    for species in (LYNX, SALAMANDER, TURTLE):
        s = summarize(final["species"][species]["selected"])
        lines.append(f"| {species} | {s['ami']:.4f} | {s['pair_precision']:.4f} | {s['pair_recall']:.4f}"
                     f" | {s['false_merge_pairs']} / {s['false_split_pairs']} |")
    lines.extend([
        "",
        "identity benchmark 的 Calib 选定结果已在 graph ablation 逐张回放。candidate ablation 保留了三种监督聚类配置，"
        "因此历史对照和最终 Holdout 可逐张核对。角蜥采用 graph ablation 的 raw ALIKED 1024、"
        "Partial Affine 和 Average 0.55。",
        "",
        "## 官方未标注图像最终推理",
        "",
        "每个已知训练身份最多取两张参考图，优先复用描述子并选择不同已知视角。"
        "复用 DINOv2 的完整向量。仅提取官方推理所需的缺失局部特征，包括图库缺失参考。"
        "有图库锚点的输出引用真实训练身份，其余输出物种内新簇。官方图像没有公开真值。",
        "",
        "| 物种 | 官方 Query | 图库图片 | 锚定 Query | 预测簇 | 单例 | 最大簇 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for species, item in deploy["species"].items():
        lines.append(f"| {species} | {item['queries']} | {item['gallery_images']} | {item['gallery_assigned']} | "
                     f"{item['clusters']} | {item['singletons']} | {item['largest_cluster']} |")
    feature_runs = [res for item in deploy["species"].values() for res in item["resources"]]
    peak_calib = max(r["match"]["peak_allocated_mib"] for r in matches if r["match"])
    peaks = [res["feature_resources"]["peak_allocated_mib"] for res in feature_runs if res["feature_resources"]]
    peaks += [shard["peak_allocated_mib"] for res in feature_runs for shard in res["match_shards"]]
    lines.extend([
        "",
        f"输出 {deploy['images']} 行 [官方预测](inference/final_predictions.csv)。"
        f"推理新提取 {sum(r['new_descriptor_images'] for r in feature_runs)} 个图像–提取器条目，"
        f"补匹配 {sum(r['new_pairs'] for r in feature_runs):,} 个图对–方法条目。"
        "角蜥直接复用已核对的完整簇成员。",
        "",
        f"Calib 耗时 {calib['wall_seconds']:.1f} 秒，PyTorch GPU 峰值分配 {peak_calib:.1f} MiB。"
        f"Holdout 耗时 {final['wall_seconds']:.1f} 秒。官方推理耗时 {deploy['wall_seconds']:.1f} 秒，"
        f"最高单 worker PyTorch GPU 峰值分配 {max(peaks, default=0):.1f} MiB。"
        "详细分片耗时、哈希、输入和显存见 [推理 JSON](inference/summary.json)。",
        "",
        "## 复跑与待改进事项",
        "",
        "- 蝾螈的候选扩展增加了覆盖，三条额外正对均未达到现有阈值。下一阶段应先复核跨视角分数，"
        "以及 spots 裁剪在两种视角的有效区域。",
        "- 海龟可先检查 Top-10 新引入的误合并证据，再决定是否另设一个单独控制实验。",
        "- 猞猁跨侧失败主要来自候选排序和缺少异侧参考图。MiewID 需确认书面授权后再开展。",
        "",
        "[Calib JSON](calib.json) · [冻结配置](frozen_config.json) · [Holdout JSON](holdout.json)"
        " · [阶段日志](candidate_ablation.log)。复跑命令见 candidate ablation 工作目录的 README。",
    ])
    part = target / "candidate_ablation_report.md.part"
    part.write_text("\n".join(lines) + "\n", encoding="utf-8")
    part.replace(target / "candidate_ablation_report.md")
