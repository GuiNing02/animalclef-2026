"""Summarize the verified release artifacts without reading official identity labels."""

import argparse
from pathlib import Path

from artifact_layout import artifact_dir
from global_embeddings import load_json, sha256_file
from benchmark_release_scoring import aggregate
from complete_local_matches import progress


def scalar(value):
    return "—" if value is None else f"{value:.5f}"


def row(*fields):
    return "| " + " | ".join(map(str, fields)) + " |"


def show_trial(label, trial):
    metrics = aggregate(trial)
    return row(label, scalar(metrics["ari"]), scalar(metrics["ami"]), scalar(metrics["pair_precision"]),
               scalar(metrics["pair_recall"]), metrics["false_merge_pairs"], metrics["false_split_pairs"])


def report(project):
    folder = artifact_dir(project, "release_evaluation")
    plan = load_json(folder / "work_plan.json")
    evidence_path = folder / "evidence_completed.json"
    bench_path = folder / "calib_summary.json"
    confirm_path = folder / "confirm/results.json"
    official_path = folder / "official/inference.json"
    lines = [
        "# AnimalCLEF 2026 release evaluation",
        "",
        "baseline submission Kaggle 实际成绩为 Private 0.39656、Public 0.35700。0.55 是后续研发目标。",
        "",
        "## 数据与规则",
        "",
        "沿用 embedding benchmark seed 61423。基准比较使用相同的 Fit/Calib 抽样图像与原有 Gallery/Query 角色。",
        "通过身份、SHA-256 和 200 对已知近重复候选的隔离检查。候选构造仅能看到 Query 姿态、"
        "全局向量和 Gallery 身份。Top-5/20/50 是每张 Query 的邻居上限。固定的 Gallery 与"
        "蝾螈跨视角候选另计。合并双向重复图对后，各排名器的唯一边数可以不同。",
        "",
        "baseline submission 历史回放使用原参数，参数可能曾见过新划分的身份。正式对照用新 Fit 重拟合。",
        "Calib 和历史 baseline submission Holdout 的指标分别解释。拟合单特征概率时，Logistic 的斜率若非正，"
        "改为单调 Isotonic。局部特征只在候选分支存在，匹配失败与未计算分别编码。",
        "",
        "ImageCLEF 列出 MegaDescriptor 为主办方提供的预训练模型。固定模型卡标记 CC BY-NC 4.0，"
        "本轮限非商业课程用途。Kaggle Rules 页未返回可读正文。海龟的 SeaTurtleIDHeads 与 "
        "SeaTurtleID2022 有来源重叠风险，缺少逐图预训练清单，Mega 路线结果不能用于证明无重叠泛化。",
        "本轮保留无 Mega 海龟对照。"
        " [ImageCLEF 官方说明](https://www.imageclef.org/AnimalCLEF2026)"
        " · [Kaggle Rules](https://www.kaggle.com/competitions/animal-clef-2026/rules)"
        " · [Mega-L 模型卡](https://huggingface.co/BVRA/MegaDescriptor-L-384/tree/33b3c6f4ee0c386a4126cc3dcd23843920613fa1)",
        "",
        "## 局部匹配",
        "",
        row("分支", "计划记录", "复用匹配", "已写入 / 计划新增", "新提取描述子", "状态"),
        row("---", "---:", "---:", "---:", "---:", "---"),
    ]
    evidence = load_json(evidence_path) if evidence_path.exists() else None
    if evidence is not None and evidence["work_plan_sha256"] != sha256_file(folder / "work_plan.json"):
        raise ValueError("Evidence manifest does not match its work plan")
    for branch, path in plan["jobs"].items():
        job = load_json(path)
        status = "100% 经核验" if evidence else "GPU 工程进行中"
        done, total = (job["match_pairs"], job["match_pairs"]) if evidence else progress(Path(path))
        lines.append(row(branch, job["cached_pairs"] + job["match_pairs"], job["cached_pairs"], f"{done}/{total}",
                         len(job["extract_indices"]) - job.get("copied_descriptor_images", 0), status))
    lines += [
        "",
        "完整性检查按候选图对和 keypoint cap 对齐，每个必需分支的记录须齐全。"
        "蝾螈全图对覆盖 265 张 Calib 图像的 34,980 个唯一图对，包含 Gallery–Gallery。"
        "全图对只作诊断，发布候选使用可控的 Top-K。",
        "",
        "第一次启动的 worker 缺少原始数据路径配置，修正后继续同一候选计划。"
        "本次开发提取先查 identity benchmark 主缓存，有 715 条分支描述子可从 candidate ablation 补充缓存复用却重新提取了。"
        "新运行和发布过程会校验签名后复用补充缓存。"
        "Calib 初次启动因校准变量覆盖图像变量退出，修复后由同一密封缓存重跑。",
    ]
    if evidence:
        shards = [shard for entry in evidence["sources"].values() for shard in entry["shards"]]
        lines.extend(["", f"补算使用五张 TITAN X Pascal。匹配显存最高 "
                      f"{max(d['peak_allocated_mib'] for d in shards):.2f} MiB。"
                      f"本次补算流程用时 {evidence['wall_seconds'] / 60:.2f} 分钟。"])
    if bench_path.exists():
        summary = load_json(bench_path)
        lines += ["", "## 相同 Calib 协议下的比较", ""]
        for species, item in summary["species"].items():
            full = load_json(folder / "calib" / f"{species}.json")
            fit, cal = (item["cohorts"][name] for name in ("fit", "calib"))
            lines += [
                f"### {species}",
                "",
                f"Fit {fit['images']} 张 / {fit['identities']} 个身份。Calib {cal['images']} 张 / "
                f"{cal['identities']} 个身份，{cal['query']} 张 Query，{cal['gallery']} 张 Gallery。",
                "",
                row("候选", "唯一图对", "真实正对覆盖", "各分支原缓存→补齐"),
                row("---", "---:", "---:", "---"),
            ]
            for name, k in item["coverage"].items():
                branches = "，".join(f"{method} {v['historic']}→{v['computed']}"
                                   for method, v in k["branches"].items())
                lines.append(row(name, k["edges"], f"{k['positive_candidates']}/{k['possible_positives']}", branches))
            lines += ["", row("原阈值对照 (blend Top-20)", "ARI", "AMI", "Precision", "Recall", "误合并", "误拆分"),
                      row("---", "---:", "---:", "---:", "---:", "---:", "---:")]
            for name, trial in full["inherited_threshold"]["blend_20"].items():
                lines.append(show_trial(name, trial))
            lines += ["", row("候选和评分", "策略", "阈值", "Mixed ARI", "Known ARI", "Unknown ARI"),
                      row("---", "---", "---:", "---:", "---:", "---:")]
            for name, outcomes in full["tuned"].items():
                for model, data in outcomes.items():
                    best = data["best"]
                    result = best["metrics"]
                    lines.append(row(f"{name} / {model}", best["method"], best["threshold"],
                                     scalar(result["mixed_query"]["ari"]), scalar(result["known_query"]["ari"]),
                                     scalar(result["unknown_query"]["ari"])))
            base, chosen = item["fit_only_baseline"], item["calib_candidate"]
            lines += ["", f"Fit-only 基准 {base['candidate_plan']} / {base['method']} / {base['threshold']}。"
                      f"选出 {chosen['scoring_model']} / {chosen['candidate_plan']} / "
                      f"{chosen['method']} / {chosen['threshold']}。"
                      f"{'进入 Confirm' if item['advances_to_confirm'] else '无 challenger 达到预设标准'}。", ""]
            if species == "SalamanderID2025":
                top50 = item["coverage"]["blend_50"]["top_side_positives"]
                full_grid = full["tuned"]["all"]
                full_ari = max(aggregate(bundle["best"])["ari"] for bundle in full_grid.values())
                lines += [f"Top-50 覆盖 {top50['inside']} / {top50['total']} 个俯视–侧视正对。"
                          f"全图对的最佳 Calib ARI 为 {full_ari:.5f}，作为候选截断诊断。", ""]
            if species == "SeaTurtleID2022":
                comparison = (
                    ("无 Mega LightGBM", "no_mega_lgbm"), ("Mega-L 原始余弦", "mega_l_raw"),
                    ("Mega-L 单调校准", "mega_l_monotonic"), ("Mega-L + 局部 + LightGBM", "lgbm"),
                )
                for description, key in comparison:
                    best = max(aggregate(result[key]["best"])["ari"] for result in full["tuned"].values()
                               if key in result)
                    lines.append(f"- {description}的最佳 Calib ARI 为 {best:.5f}。")
                lines.append("")
    else:
        lines += ["", "## 相同 Calib 协议下的比较", "", "待匹配完整性核验后评分。"]
    if confirm_path.exists() or (folder / "frozen_config.json").exists():
        if confirm_path.exists():
            records = load_json(confirm_path)["species"]
        else:
            records = {path.stem: load_json(path) for path in sorted((folder / "confirm").glob("*.json"))}
        lines += ["", "## 冻结后的独立 Confirm", "",
                  "全部完成。" if confirm_path.exists() else "正在执行。下表列出已完成的物种。", "",
                  row("物种", "图像/身份", "基准→新版 ARI", "AMI", "Precision", "Recall", "误合并", "误拆分", "发布决定"),
                  row("---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---")]
        for species, item in records.items():
            trials = item["metrics"]
            reference = aggregate(trials["fit_only_baseline"])
            trial = aggregate(trials["challenger"]) if "challenger" in trials else None
            fields = []
            for key in ("ari", "ami", "pair_precision", "pair_recall", "false_merge_pairs", "false_split_pairs"):
                fmt = str if key.startswith("false_") else scalar
                fields.append(f"{fmt(reference[key])} → {fmt(trial[key]) if trial else '—'}")
            lines.append(row(species, f"{item['images']}/{item['identities']}", *fields,
                             "更新" if item["adopt_challenger"] else "沿用 baseline submission"))
        lines.extend(["", "猞猁 Confirm 只有 11 个身份。海龟由 1,802 张图像精确去重为 1,801 张。"])
    else:
        lines += ["", "## Confirm", "", "封存，尚未评分。"]
    if official_path.exists():
        result = load_json(official_path)
        lines += ["", "## 官方推理", "",
                  f"完成 {result['queries']} 张 Query 的提交格式核验。仍用 baseline submission 的物种为 "
                  f"{'、'.join(result['fallback_species'])}。",
                  f"提交文件 SHA-256 为 `{result['validation']['submission_sha256']}`。"
                  "未上传 Kaggle，无新增线上分数。"]
        counts = result["validation"]["cluster_counts"]
        lines.extend(["", f"官方推理与导出用时 {result['wall_seconds'] / 60:.2f} 分钟。各物种簇数为 "
                      + "、".join(f"{name} {count}" for name, count in counts.items()) + "。"])
        for species, update in result["updates"].items():
            conflict = update["anchors"]["clusters_with_multiple_gallery_ids"]
            resources = update["resources"].values()
            copied = sum(entry["copied_descriptor_images"] for entry in resources)
            extracted = sum(entry["extracted_images"] for entry in resources)
            lines.append(f"{species} 复用补充缓存中的 {copied:,} 条分支描述子，新提取 {extracted:,} 条。"
                         f"图库身份冲突的中间簇有 {conflict} 个。")
        lines.append("联合聚类在导出时按每张 Query 得分最高的图库身份锚定。该检查仅记录结构，"
                     "官方 Query 身份未知。")
        texas = load_json(folder / "official/texas_structure.json")
        lines += ["", f"角蜥无监督对照共 {texas['images']} 张图像、{texas['matched_pairs']:,} 条匹配。"
                  "候选使用相同活跃边预算，最终保留 baseline submission。", "",
                  row("角蜥对照", "簇数", "单例", "Top-5 互惠率", "与 ALIKED 邻居 Jaccard"),
                  row("---", "---:", "---:", "---:", "---:")]
        for name, trial in texas["trials"].items():
            size = trial["size_profile"]
            lines.append(row(name, size["clusters"], size["singletons"], scalar(trial["reciprocity"]),
                             scalar(trial["top_k_jaccard_with_aliked"])))
    else:
        lines += ["", "## 官方推理", "", "尚未生成新版本。未上传 Kaggle。"]
    lines += ["", "运行命令在 README 的 release evaluation 节。每个物种的完整指标、模型、图对覆盖和 GPU 资源见相邻 JSON 和日志。"]
    target = folder / "release_report.md"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    report(parser.parse_args().project.resolve())
