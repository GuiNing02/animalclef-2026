"""Render the graph ablation report from a completed benchmark run."""

from pathlib import Path

from global_embeddings import load_json
from graph_ablation import ari


def number(value):
    return "—" if value is None else f"{value:.4f}"


def trio(result):
    return " / ".join(number(ari(result, population)) for population in (
        "mixed_query", "known_query", "unknown_query",
    ))


def report(target: Path):
    replay = load_json(target / "baseline_replay.json")
    calib = load_json(target / "calib_trials.json")
    frozen = load_json(target / "frozen_config.json")
    outer = load_json(target / "holdout_metrics.json")
    texas = load_json(target / "texas" / "summary.json")
    env = load_json(target / "environment.json")
    n_replays = sum(len(item["runs"]) for item in replay["species"].values())
    settings = frozen["options"]
    lines = [
        "# AnimalCLEF 2026 graph ablation 实验报告",
        "",
        "## 协议与基线回放",
        "",
        f"局部实验使用 seed_{frozen['seed']}。identity benchmark 的三个 seed 共用外层身份。"
        "概率校准沿用已保存的 Fit 参数。候选配置、阈值和重排权重由 Calib 确定，"
        "冻结后评估一次 Holdout。图库图片不进入 Query 评分。",
        "",
        f"从冻结缓存逐张复现了 {n_replays} 个 identity benchmark 配置的 Holdout Query 标签。"
        f"运行环境为 Python {env['python']}、PyTorch {env['torch']}、NumPy {env['numpy']}。"
        "模型使用 FP32，MiewID 保持禁用。数据来自官方集合。",
        "",
        "## 固定阈值消融",
        "",
        "| 物种 | 原始 Calib ARI | Mutual KNN 各 k 的 Calib ARI | 可靠性门控 | Mutual KNN + 门控 |",
        "|---|---:|---|---|---|",
    ]
    for species, analysis in calib["species"].items():
        trials = analysis["fixed_cut_ablation"]
        mutual = "、".join(f"{case['k']} → {number(ari(case))}" for case in trials["mutual_knn"])
        lines.append(f"| {species} | {number(ari(trials['original']))} | {mutual} | 跳过 | 跳过 |")
    lines.extend([
        "",
        "固定阈值筛选后，没有物种达到可靠性门控的前置条件。"
        f"保留标准要求 Calib Mixed ARI 至少提高 {settings['minimum_ari_gain']:.2f}，"
        f"Known 和 Unknown 任何一组的 ARI 下降至多 {settings['maximum_subgroup_ari_loss']:.2f}，"
        "且改进在至少两个网格设置中出现。",
        "",
        "阈值对照包含原阈值及其上下各 0.05 的值。图改动要超过同一物种中重新比较过阈值的原始方法。"
        "全部尝试、未通过的设置以及每个配置的图统计保存在 [Calib JSON](calib_trials.json)。",
        "",
        "## 按物种冻结的外层结果",
        "",
        "| 物种 | 采用配置 | Calib ARI 原始 → 采用 | Holdout Mixed / Known / Unknown ARI 原始 | Holdout Mixed / Known / Unknown ARI 采用 |",
        "|---|---|---|---|---|",
    ])
    for species, record in outer["species"].items():
        original, adopted = record["original"], record["recommended"]
        tuned = frozen["species"][species]
        k = f" k={adopted['k']}" if adopted["k"] is not None else ""
        desc = f"{adopted['model']} · {adopted['clustering']} · {adopted['threshold']:.2f}{k}"
        lines.append(f"| {species} | {desc} | {number(tuned['calib_original_ari'])} → "
                     f"{number(tuned['calib_recommended_ari'])} | {trio(original)} | {trio(adopted)} |")
    lines.extend(["", "采用的融合器和局部组件", ""])
    for species, record in outer["species"].items():
        selected = record["recommended"]["model"]
        runs = replay["species"][species]["runs"]
        choice = runs[selected]["choice"]
        if "component_runs" in choice:
            components = [(name, runs[name]["choice"], choice["weights"][name])
                          for name in choice["component_runs"]]
            global_weight = choice["weights"]["dinov2"]
        else:
            global_weight = choice.get("global_weight", 1.0 if selected == "dinov2" else 0.0)
            components = [(choice["method"], choice, 1 - global_weight)] if "method" in choice else []
        local = [f"{weight:.2f} {method} {spec['variant']} cap={spec['keypoint_cap']} "
                 f"{spec['geometry']}/{spec['calibrator']}" for method, spec, weight in components]
        label = " + ".join([f"{global_weight:.2f} DINOv2", *local])
        lines.append(f"- {species} 使用 {label}。")
    lines.extend([
        "",
        "| 物种和 Query 范围 | AMI | 簇配对 P/R | 抽样配对 ROC-AUC / AP / Brier | 误合并 / 误拆分对 | 簇数 |",
        "|---|---:|---|---|---|---:|",
    ])
    for species, row in outer["species"].items():
        for population, data in row["recommended"]["scores"].items():
            cluster, pair = data["clustering"], data["calibrated_pairs"]
            lines.append(f"| {species} {population} | {number(cluster['ami'])} | "
                         f"{number(cluster['pair_precision'])} / {number(cluster['pair_recall'])} | "
                         f"{number(pair['roc_auc'])} / {number(pair['average_precision'])} / {number(pair['brier'])} | "
                         f"{cluster['false_merge_pairs']} / {cluster['false_split_pairs']} | {cluster['clusters']} |")
    lines.extend([
        "",
        "抽样配对列使用两端均为相应 Query 的固定正负样本。Brier 反映该抽样分布。"
        "簇配对指标使用该组全部 Query 对。完整 JSON 另列同一抽样集合上的有效边分数、样本数和不可计算的指标。",
        "",
        "## 跨视角证据与猞猁 Top-50",
        "",
    ])
    for species, role in (("LynxID2025", "left_right"), ("SalamanderID2025", "top_side")):
        graph = calib["species"][species]["fixed_cut_ablation"]["original"]["graph"][role]
        lines.append(f"- {species} 的 Calib 跨视角候选含 "
                     f"{graph['local_candidate_positive_pairs']}/{graph['possible_positive_pairs']} 个潜在正对。")
    rerank = calib["lynx_top50"]
    lines.extend(["", "| 方法 | Calib 配对覆盖 | 冻结局部权重 | Holdout Top-1 / Top-5 | 左右跨视角 Holdout Top-1 / Top-5 |",
                  "|---|---|---:|---|---|"])

    def hits(scores):
        return f"{number(scores['top1'])} / {number(scores['top5'])}"

    dino = outer["lynx_top50"]["dino"]
    lines.append(f"| DINOv2 | 全部图库候选 | 0.00 | {hits(dino['all_known'])} | {hits(dino['cross_left_right'])} |")
    for method, result in outer["lynx_top50"]["methods"].items():
        count = rerank["methods"][method]
        metrics = result["scores"]
        lines.append(f"| {method} | {count['matched_pairs']}/{count['required_pairs']} | {result['weight']:.2f} | "
                     f"{hits(metrics['all_known'])} | {hits(metrics['cross_left_right'])} |")
    lines.extend([
        "",
        "跨视角指标只在左右视角候选内排序。对应 Query 数、正对数和可命中 Query 数均写入 JSON。",
        "",
        "## 德州角蜥无监督结果",
        "",
        f"对 {texas['images']} 张官方图像完成 DINOv2 原图及 ALIKED raw、ventral 检索。"
        f"每种 ALIKED 裁剪和关键点上限均有 {texas['pairs_per_crop_cap']:,} 个唯一图对。"
        "没有公开身份标签，监督字段留空。",
        "",
        "| 1024 / Partial Affine | Top-10 互选比例 | 邻居置信度中位 | 平均链接阈值 0.55 的簇 / 单例 / 最大簇 |",
        "|---|---:|---:|---|",
    ])
    for variant in ("raw", "lizard_ventral"):
        row = texas["cases"][f"aliked/{variant}/1024/affine"]
        cluster = row["cluster_profiles"]["average"]["0.55"]
        lines.append(f"| {variant} | {number(row['top_k_reciprocity'])} | "
                     f"{number(row['median_neighbor_match_confidence'])} | "
                     f"{cluster['clusters']} / {cluster['singletons']} / {cluster['max_size']} |")
    similarity = texas["graph_stability"]["1024/affine"]["raw_ventral_topk_jaccard"]
    lines.extend([
        "",
        f"上述两种裁剪的 Top-10 平均 Jaccard 为 {number(similarity)}。"
        "默认浏览配置为 raw ALIKED 1024、Partial Affine、Average 0.55。"
        "同时保留全部裁剪、几何和阈值的邻居与簇成员，便于检查主观上合理的近邻及裁剪敏感性。",
        "",
        "## 资源、失败实验与复跑",
        "",
        f"- 基线回放耗时 {replay['wall_seconds']:.2f} 秒。Calib 含重排补算共 {calib['wall_seconds']:.2f} 秒。"
        f"Holdout 缓存评估耗时 {outer['wall_seconds']:.2f} 秒。角蜥报告耗时 {texas['wall_seconds']:.2f} 秒。",
        (f"- 新增 GPU 峰值分配量 {calib['gpu_peak_allocated_mib']:.2f} MiB，来自猞猁 Calib 缺失图对匹配。"
         "其余运行使用 CPU 缓存，资源明细见 JSON 和日志。"
         if calib["gpu_peak_allocated_mib"] else "- 本次运行采用 CPU 缓存，新增 GPU 峰值分配量为 0 MiB。"),
        "- 完整失败或跳过设置见 Calib JSON，运行错误见日志。可靠性和额外簇一致性规则未进入推荐配置。",
        "- 后续可优先复核跨视角候选覆盖和角蜥裁剪敏感性。MiewID 需获得授权后再开展。",
        "",
        "确定配置与输入哈希见 [冻结配置](frozen_config.json)。"
        "完整评分见 [Holdout JSON](holdout_metrics.json) 和 [角蜥 JSON](texas/summary.json)。"
        "运行命令见 graph ablation 检出的 README。复跑时使用新的输出目录。",
    ])
    temporary = target / "graph_ablation_report.md.part"
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(target / "graph_ablation_report.md")
