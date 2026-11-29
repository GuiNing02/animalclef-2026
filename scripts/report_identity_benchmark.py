"""Render the identity benchmark report from verified artifacts."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from global_embeddings import DEFAULT_CONFIG, BENCHMARK_ROOT, config, load_json, store_json


SPECIES = {
    "LynxID2025": "欧亚猞猁",
    "SalamanderID2025": "火蝾螈",
    "SeaTurtleID2022": "赤蠵龟",
    "TexasHornedLizards": "德州角蜥",
}


def fmt(value):
    return "—" if value is None else f"{value:.4f}"


def score(run, population="mixed_query"):
    return run.get("scores",{}).get(population,{}).get("ari")


def resources(options, name):
    local = BENCHMARK_ROOT/"local_features"/options["name"]/name
    match = BENCHMARK_ROOT/"pair_benchmark"/options["name"]/name
    feature_times, match_times, peaks = [], [], []
    done = []
    for path in sorted(local.glob("*/*.json")):
        record=load_json(path)
        feature_times.append(record["incremental_seconds"])
        peaks.append(record["peak_allocated_mib"])
        done.append(record["cached_count"])
    for path in sorted(match.glob("*/*/part_*.csv.json")):
        record=load_json(path)
        match_times.append(record["wall_seconds"])
        peaks.append(record["peak_allocated_mib"])
    return {
        "cached_images_across_variants":sum(done),
        "feature_worker_seconds":sum(feature_times),"match_worker_seconds":sum(match_times),
        "peak_allocated_mib":max(peaks) if peaks else None, "complete_match_shards":len(match_times),
    }


def render(options):
    project=options["name"]
    logs=BENCHMARK_ROOT/"reports"/project
    logs.mkdir(parents=True,exist_ok=True)
    audit=load_json(BENCHMARK_ROOT/"dataset_audit"/project/"summary.json")
    dino=load_json(BENCHMARK_ROOT/"dinov2"/project/"summary.json")
    smoke=load_json(BENCHMARK_ROOT/"dinov2"/project/"single_image"/"runtime.json")
    split_plan=load_json(BENCHMARK_ROOT/"splits"/project/"summary.json")
    texas_path=BENCHMARK_ROOT/"clustering"/project/"TexasHornedLizards_unlabeled.json"
    texas=load_json(texas_path) if texas_path.is_file() else None
    latest=options["local_evaluation_seeds"][-1]

    stamp=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    lines=[
        "AnimalCLEF 2026 identity benchmark 基准报告",stamp,"",
        "实验协议",
        "MiewID disabled。使用 .venv-animalclef 中的 PyTorch 2.5.1+cu121 和 TITAN X Pascal，模型推理为 FP32。",
        "使用原有 seed_7、seed_42、seed_2026 的身份分区及 fit_allowed 标记，兼容已有本地划分。"
        "各分区只从自身身份建立 gallery/query。外层未知身份及外层已知身份均未参与拟合或阈值选择。",
        "DINOv2 跑三个身份划分。局部复合实验、裁剪与校准比较使用 seed_2026。"
        "三个划分共享固定外层身份，因此不是三个独立外层样本。",
        "每个身份最多选择 5 张用于配对实验。正对按视角与日期跨层抽样，每身份上限 12。"
        "难负来自不同身份的高余弦候选，随机负排除已选难负。",
        "聚类局部边来自每张图 Top-5、图库候选及蝾螈额外跨视角 Top-2。"
        "正对采样只用于训练或离线配对指标，不强制补入推理图。",
        "匹配率为匹配数除以两图较少的关键点数。RANSAC 阈值在长边 640 的坐标中为 3 像素。"
        "空间覆盖率为匹配点或内点凸包面积占对应图像面积的比例。",
        "猞猁与海龟重排在外层预先抽样的查询上实跑每个可用 Top-50 图库候选。"
        "另对全部已知外层查询补齐了 Top-50 的 ALIKED/DISK 重排。图库规模不足 50 时使用全部图库。",
        "Logistic / Isotonic 在 fit 配对拟合，权重、阈值、聚类方式只用 calib 的 query ARI 选择。"
        "最终 ARI、AMI、错误合并/拆分在 holdout query 上计算，图库不计分。"
        "错误合并/拆分以错误图对数计，Brier 在采样配对分布上测量。",
        "",
        "数据核查",
        f"元数据共 {audit['images']} 张。SHA-256 判定完全重复，63 位 pHash 汉明距离 ≤4 作为近重复候选。",
        "物种 | 训练图 | 公开身份 | 测试图 | 缺失/无法解码 | 完全重复组 | 近重复候选对",
    ]
    for dataset,name in SPECIES.items():
        values=audit["datasets"][dataset]
        splits=values["splits"]
        errors=sum(row["missing_files"]+row["read_errors"] for row in splits.values())
        lines.append(f"{name} | {splits.get('train',{}).get('images',0)} | {splits.get('train',{}).get('identities',0)} | "
                     f"{splits['test']['images']} | {errors} | {values['exact_duplicate_groups']} | {values['nonexact_phash_candidate_pairs']}")
    lines += [
        "",
        "DINOv2 与全局特征",
        f"Meta ViT-B/14 commit {dino['model']['revision']}。Apache-2.0，checkpoint SHA-256 {dino['model']['checkpoint_sha256']}。",
        f"518×518，{dino['images']} 张 × {dino['embedding_dim']} 维。"
        f"单图冷启动推理 {smoke['inference_seconds']:.3f} 秒、显存峰值 {smoke['peak_allocated_mib']:.2f} MiB。",
        f"全量 batch 4、四张 Pascal 卡，最长分片 {dino['longest_shard_seconds']:.1f} 秒，"
        f"累计推理 {dino['sum_inference_seconds']:.1f} GPU 秒、峰值 {dino['peak_allocated_mib']:.2f} MiB。",
        "分别保存原始 embedding、L2 embedding、按物种的完整 cosine 矩阵、Top-50 索引和分数。",
        "",
        "外层混合 Query ARI（seed_2026）",
        "物种 | DINOv2 | ALIKED | DISK | SuperPoint Open | 仅用 calib 选择的最终结果",
    ]
    reports={}
    for dataset,name in SPECIES.items():
        global_runs={}
        for seed in options["seeds"]:
            path=BENCHMARK_ROOT/"clustering"/project/"global"/f"seed_{seed}"/dataset/"metrics.json"
            if path.is_file():
                global_runs[str(seed)]=load_json(path)["runs"]["dinov2"]
        wanted="full" if dataset in ("SalamanderID2025","SeaTurtleID2022") else "raw"
        local_path=BENCHMARK_ROOT/"clustering"/project/wanted/f"seed_{latest}"/dataset/"metrics.json"
        outcome=load_json(local_path) if local_path.is_file() else None
        best=outcome["selected_by_threshold_validation"] if outcome else "dinov2"
        local_runs=outcome["runs"] if outcome else {}
        dino_run=local_runs.get("dinov2",global_runs.get(str(latest),{}))
        final=local_runs.get(best,dino_run)
        rerank_path=BENCHMARK_ROOT/"clustering"/project/"full_known_rerank"/f"{dataset}.json"
        reports[dataset]={"global":global_runs,"selected":outcome,"resources":resources(options,dataset),
                          "full_known_rerank":load_json(rerank_path) if rerank_path.is_file() else None}
        lines.append(f"{name} | {fmt(score(dino_run))} | {fmt(score(local_runs.get('aliked',{})))} | "
                     f"{fmt(score(local_runs.get('disk',{})))} | {fmt(score(local_runs.get('superpoint-open',{})))} | "
                     f"{best if final else '无公开真值'} {fmt(score(final))}")
    lines += ["","各物种明细"]
    for dataset,name in SPECIES.items():
        entry=reports[dataset]
        resources_data=entry["resources"]
        lines += [
            name,
            f"局部缓存图片条目 {resources_data['cached_images_across_variants']}，"
            f"提取累计 {resources_data['feature_worker_seconds']:.1f} worker 秒，"
            f"匹配累计 {resources_data['match_worker_seconds']:.1f} worker 秒，"
            f"局部显存峰值 {fmt(resources_data['peak_allocated_mib'])} MiB。",
        ]
        for seed,row in entry["global"].items():
            retrieval=row["known_retrieval"]
            lines.append(f"  DINOv2 seed {seed} ARI {fmt(score(row))}，"
                         f"Top-1 / Top-5 {fmt(retrieval['top1'])} / {fmt(retrieval['top5'])}，"
                         f"已知查询 {retrieval['known_queries']}。")
        if entry["full_known_rerank"]:
            rerank=entry["full_known_rerank"]
            initial=rerank["cosine_only"]
            lines.append(f"  全部 {initial['known_queries']} 个外层已知查询的 Top-50 图库重排")
            for method, row in rerank["matchers"].items():
                measured=row["retrieval"]
                lines.append(f"    {method} 评分图对 {row['scored_pairs']}，"
                             f"Top-1 {fmt(initial['top1'])} → {fmt(measured['top1'])}，"
                             f"Top-5 {fmt(initial['top5'])} → {fmt(measured['top5'])}。")
        outcome=entry["selected"]
        if outcome:
            key=outcome["selected_by_threshold_validation"]
            selected=outcome["runs"][key]
            weights=selected.get("weights")
            if weights is None:
                alpha=selected.get("global_weight",1.)
                weights={"dinov2":alpha}
                if "method" in selected:
                    weights[selected["method"]]=1-alpha
            lines.append(f"  验证集选择 {key}，权重 {weights}，聚类 {selected['clustering']}，"
                         f"阈值 {selected['threshold']}，Known / Unknown ARI "
                         f"{fmt(score(selected,'known_query'))} / {fmt(score(selected,'unknown_query'))}。")
            for name in ("best_fusion", "best_ensemble"):
                if name not in outcome["runs"]:
                    continue
                run = outcome["runs"][name]
                component = run.get("weights") or {"dinov2":run["global_weight"],
                                                      run["method"]:1-run["global_weight"]}
                lines.append(f"  {name} 权重 {component}，{run['clustering']}，阈值 {run['threshold']}，"
                             f"验证 ARI {fmt(run['calibration_ari'])}，外层 ARI {fmt(score(run))}。")
            for method,row in outcome["runs"].items():
                if method in {"dinov2","best_fusion","best_ensemble"}:
                    continue
                pair=row["pair_metrics"]
                mixed=row["scores"]["mixed_query"]
                lines.append(f"    {method}，cap {row['keypoint_cap']}，{row['geometry']}/{row['calibrator']}，"
                             f"ARI {fmt(mixed['ari'])}，AMI {fmt(mixed['ami'])}，AUC {fmt(pair['roc_auc'])}，"
                             f"AP {fmt(pair['pr_auc_average_precision'])}，"
                             f"P/R {fmt(pair['precision'])}/{fmt(pair['recall'])}，Brier {fmt(pair['brier'])}，"
                             f"簇数 {mixed['clusters']}，误合并/拆分 {mixed['false_merge_pairs']}/{mixed['false_split_pairs']}。")
                if method in {"aliked","disk","superpoint-open"}:
                    if row.get("top50_rerank"):
                        lines.append("      Top-50 重排 " + json.dumps(row["top50_rerank"],ensure_ascii=False))
                    if row.get("view_slices"):
                        lines.append("      视角分组 " + json.dumps(row["view_slices"],ensure_ascii=False))
            lines.extend(f"  未完成 {message}" for message in outcome["unavailable"])
        elif dataset!="TexasHornedLizards":
            lines.append("  局部精度指标等待完整配对表。")
        if dataset=="TexasHornedLizards" and texas is not None:
            lines.append("  官方图像缺少身份标签，ARI、校准、最佳融合和最优阈值均不可评估。")
            for variant,rows in texas["local"].items():
                for cap,row in rows.items():
                    geometry=row["geometry"]
                    lines.append(f"  {variant} cap {cap} 完成 {row['pairs']}/{texas['expected_pairs']} 图对，"
                                 f"平均匹配 {fmt(row['average_matches'])}，"
                                 f"仿射/单应非零分数图对 {geometry['affine']['positive_score_pairs']}/"
                                 f"{geometry['homography']['positive_score_pairs']}。")
        lines.append("")
    lines += [
        "区域与可比性",
        "蝾螈 body/aligned/spots 使用黄色区域启发式。aligned 归一化身体主轴，头尾 180° 尚未标准化。"
        "海龟原图以头部为主，head 对比采用宽松中心裁剪。当前缺少已验证的眼周检测框。"
        "角蜥 ventral 为保留宽边的腹部提议，以官方原图比较并保留原图的手部和环境。",
        "SuperPoint Open 使用 MIT 权重与 Apache-2.0 LightGlue，后者在 Magic Leap 版描述子上训练。"
        "两种 SuperPoint 变体的结果不可视为同一实验。",
        "with_external 保留单独配置。未引入无法确认图像许可或与角蜥官方隐藏测试独立性的 TCU 数据。",
        "",
        "复跑入口",
        ".venv-animalclef/bin/python -B scripts/benchmark_identity.py",
        "阶段日志、配置、checkpoint 来源、fit 参数、阈值试验、每对匹配统计和本地外层结果均保存在 identity benchmark 目录。",
    ]
    path=logs/"identity_benchmark_report.txt"
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")
    store_json(logs/"identity_benchmark_summary.json",{
        "species":reports,"texas":texas,"audit":audit,"dinov2":dino,
        "splits":split_plan,"configuration":options,"date":stamp,
    })
    print(path,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    args=parser.parse_args()
    render(config(args.config))


if __name__=="__main__":
    main()
