"""Build course figures from official data and frozen experiment artifacts."""
import argparse
import json
from shutil import copyfile
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from artifact_layout import artifact_dir
from global_embeddings import cuda, load_json, sha256_file, store_json
from local_matching import image_variant, initialize_weights
from benchmark_release_scoring import ClusterEvaluation, dense_score
from complete_local_matches import setup
from benchmark_embeddings import similarities

NAVY, TEAL, GOLD, RED, GRAY = "#183153", "#007E80", "#E3AA4D", "#B95A54", "#627285"
SPECIES = ("LynxID2025", "SalamanderID2025", "SeaTurtleID2022", "TexasHornedLizards")
SHORT = ("Lynx", "Salamander", "Sea Turtle", "Horned Lizard")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": NAVY, "text.color": NAVY,
                     "pdf.fonttype": 42})


def save(fig, out, name, vector=True):
    if vector:
        fig.savefig(out / f"{name}.pdf", facecolor="white", bbox_inches="tight", pad_inches=.06)
    else:
        fig.savefig(out / f"{name}.png", dpi=235, facecolor="white", bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


def bars(ax, values, labels, series, colors, ceiling, formatter, ylabel, offset=.022):
    x = np.arange(len(labels))
    width = .76 / len(series)
    for i, (name, color, ys) in enumerate(zip(series, colors, np.asarray(values).T)):
        bars = ax.bar(x + (i - (len(series)-1)/2)*width, ys, width*.91, label=name, color=color, zorder=3)
        for b, value in zip(bars, ys):
            ax.text(b.get_x()+b.get_width()/2, value + ceiling*offset, formatter(value),
                    ha="center", fontsize=9, color=NAVY)
    ax.set(xticks=x, xticklabels=labels, ylim=(0, ceiling), ylabel=ylabel)
    ax.grid(axis="y", color="#E1E8EF", linewidth=.8, zorder=0)
    ax.legend(loc="upper left", frameon=False, ncol=len(series), fontsize=9)


def charts(project, raw, out, figures):
    metadata = pd.read_csv(raw / "metadata.csv")
    summaries = []
    for species in SPECIES:
        rows = metadata[metadata.dataset == species]
        train = rows[rows.split == "train"]
        per_id = train.identity.value_counts()
        top_ten = int(per_id.head(10).sum())
        summaries.append({
            "train": len(train), "test": int((rows.split == "test").sum()),
            "identities": len(per_id), "singletons": int((per_id == 1).sum()),
            "median": int(per_id.median()) if len(per_id) else None,
            "maximum": int(per_id.max()) if len(per_id) else None,
            "top_ten_images": top_ten,
        })
    confirm = load_json(artifact_dir(project, "release_evaluation") / "confirm/results.json")["species"]
    retrieval = load_json(artifact_dir(project, "embedding_benchmark") / "round1/raw_cosine_review.json")["species"]
    score = load_json(artifact_dir(project, "release_evaluation") / "official_submission_result.json")["displayed_scores"]
    official = load_json(artifact_dir(project, "release_evaluation") / "official/inference.json")
    sal = load_json(artifact_dir(project, "identity_benchmark") / "clustering/official_only/full/seed_2026/SalamanderID2025/metrics.json")["runs"]
    plan = load_json(artifact_dir(project, "release_evaluation") / "candidate_plan_audit.json")["species"]["SalamanderID2025"]
    top = [[retrieval[s][m]["retrieval"]["known"]["top1"] for m in ("DINOv2", "Mega-T", "Mega-L")]
           for s in SPECIES[:3]]
    local = [[sal[run]["scores"]["mixed_query"]["ari"] for run in (m, f"{m}/region/salamander_spots")]
             for m in ("aliked", "disk")]
    metrics = [[confirm[s]["metrics"][key]["metrics"]["mixed_query"]
                for key in ("fit_only_baseline", "challenger")] for s in SPECIES[:3]]
    for name, data, series, colors, ceiling, formatter, ylabel, labels in (
        ("retrieval", top, ("DINOv2", "Mega-T", "Mega-L"), (GRAY, TEAL, GOLD), 1.02, "{:.1%}".format,
         "Known-query Top-1", ("Lynx", "Salamander", "Sea turtle")),
        ("local_ablation", local, ("Raw image", "Spot region"), (GRAY, TEAL), .66, "{:.3f}".format,
         "Mixed-query ARI", ("ALIKED", "DISK")),
    ):
        fig, ax = plt.subplots(figsize=(5.8, 2.7), layout="constrained")
        bars(ax, data, labels, series, colors, ceiling, formatter, ylabel)
        save(fig, out, name)

    rows = summaries[:3]
    percentages = [r["singletons"] / r["identities"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.8, 2.3), layout="constrained")
    ax.barh(range(3), percentages, color=[GRAY, TEAL, GRAY], height=.56)
    for i, (v, row) in enumerate(zip(percentages, rows)):
        ax.text(v+.014, i, f'{row["singletons"]}/{row["identities"]} ({v:.1%})', va="center", fontsize=11)
    ax.set(yticks=range(3), yticklabels=("Lynx", "Salamander", "Sea turtle"),
           xlim=(0, .75), xlabel="Share of labeled identities")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1))
    ax.invert_yaxis()
    save(fig, out, "singleton_distribution")
    figures.update({
        "dataset": summaries, "retrieval": top, "confirm": metrics, "score": score,
        "salamander_local_ablation": local, "salamander_coverage": plan,
        "official_clusters": official["validation"]["cluster_counts"],
    })


def diagram(out):
    fig, ax = plt.subplots(figsize=(9, 2.3), layout="constrained")
    ax.set(xlim=(0, 10), ylim=(0, 3.15))
    ax.axis("off")

    def box(x, y, w, label, subtitle, color):
        ax.add_patch(FancyBboxPatch((x, y), w, .94, boxstyle="round,pad=.07,rounding_size=.10",
                                   facecolor=color, edgecolor="none"))
        ax.text(x+w/2, y+.57, label, ha="center", fontweight="bold", fontsize=12)
        ax.text(x+w/2, y+.24, subtitle, ha="center", fontsize=9, color=GRAY)
    def arrow(x, y, u, v):
        ax.annotate("", xy=(u,v), xytext=(x,y), arrowprops={"arrowstyle":"->","color":GRAY,"lw":1.6})
    box(.15, 1.15, 1.70, "Images", "Gallery / queries", "#E8EEF6")
    box(2.17, 1.92, 2.10, "Global features", "DINOv2 / Mega-T / Mega-L", "#DEF1EE")
    box(2.17, .38, 2.10, "Local features", "ALIKED / DISK", "#F8EDD9")
    box(4.68, 1.92, 2.12, "Candidate retrieval", "Within species + gallery", "#DEF1EE")
    box(4.68, .38, 2.12, "Match verification", "LightGlue + geometry", "#F8EDD9")
    box(7.20, 1.92, 2.65, "Pair scoring", "Fixed, Logistic or LightGBM", "#E8EEF6")
    box(7.20, .38, 2.65, "Identity clustering", "Average / Chinese Whispers", "#E8EEF6")
    for endpoints in [(1.9,1.62,2.14,2.25),(1.9,1.62,2.14,.92),(4.36,2.39,4.60,2.39),
                      (4.36,.85,4.60,.85),(5.74,1.84,5.74,1.38),(6.89,2.39,7.12,2.39),
                      (6.89,.85,7.14,2.15),(8.56,1.84,8.56,1.39)]:
        arrow(*endpoints)
    save(fig, out, "pipeline")


def local_cases(project, out, raw, figures):
    _, _, _, _, cache, arrays, _ = setup(project)
    artifact = artifact_dir(project, "release_evaluation")
    frozen = load_json(artifact / "frozen_config.json")["species"]
    image_rows = pd.read_csv(raw / "metadata.csv", keep_default_na=False)
    cases = []

    def records(species, branch):
        folder = artifact / "confirm/matches" / species / branch
        stats = pd.read_csv(folder / "complete.csv.gz")
        cohort = pd.read_csv(artifact / "confirm" / f"{species}_rows.csv", keep_default_na=False)
        lookup = cohort.set_index("image_index")
        stats["same"] = stats.a.map(lookup.identity).eq(stats.b.map(lookup.identity))
        stats["different_view"] = stats.a.map(lookup.orientation).ne(stats.b.map(lookup.orientation))
        return stats, cohort, folder

    l, rows, folder = records(SPECIES[0], "aliked")
    model = frozen[SPECIES[0]]["scoring_model_payloads"]["multi_logistic"]
    selected = frozen[SPECIES[0]]["builds"]["challenger"]
    edges = pd.read_csv(artifact / "confirm/candidates" / SPECIES[0] / "challenger.csv")
    cache_sources = [({"method":"aliked"},0.,l.drop(columns=["same","different_view"]),None)]
    score = dense_score(model, rows, similarities({k:arrays[k] for k in model["globals"]},rows),
                        edges, cache_sources, artifact/"models"/SPECIES[0])
    evaluation = ClusterEvaluation(rows)
    labels, _ = evaluation.labels(score, selected["method"], selected["threshold"])
    query = rows[rows.role.eq("query")].copy()
    query["cluster"] = labels
    cluster = query.set_index("image_index").cluster
    l = l[l.a.isin(cluster.index) & l.b.isin(cluster.index)].copy()
    l["together"] = l.a.map(cluster).eq(l.b.map(cluster))
    positions = pd.Series(np.arange(len(rows)), index=rows.image_index)
    l["score"] = score[l.a.map(positions), l.b.map(positions)]

    def choose(stats, criterion, label, src, branch, sort, ascending=False):
        row = stats.loc[criterion].sort_values(sort, ascending=ascending).iloc[0]
        cases.append((label, row, src, branch))

    choose(l, l.same & l.together & l.different_view, "Lynx / same ID, cross-view", folder,"aliked","affine_inliers")
    s, _, f = records(SPECIES[1], "aliked")
    choose(s,s.same,"Salamander / spot pattern",f,"aliked","affine_inliers")
    t, _, f = records(SPECIES[2], "disk")
    choose(t,t.same & t.different_view,"Sea turtle / head texture",f,"disk","affine_inliers")
    texas = cache.matches(SPECIES[3], "raw", "aliked")
    tx = texas[(texas.cap==1024) & texas.a.isin(image_rows.index[image_rows.dataset==SPECIES[3]])]
    choose(tx,tx.affine_inliers>0,"Horned lizard / unlabeled",None,"aliked","affine_inliers")
    choose(l,~l.same & l.together,"Lynx / false merge",folder,"aliked","score")
    choose(l,l.same & ~l.together & l.different_view,"Lynx / false split",folder,"aliked","affine_inliers",True)

    import torch
    from lightglue import LightGlue
    cuda()
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    matchers = {}
    rendered = []
    for title, row, src, branch in cases:
        a,b = int(row.a), int(row.b)
        if src:
            job = load_json(src/"job.json")
            origin, variant, cap = Path(job["descriptor_source"]),job["variant"],job["cap"]
        else:
            origin = artifact_dir(project, "identity_benchmark") / "local_features/official_only/TexasHornedLizards/raw/aliked.h5"
            variant, cap = "raw", 1024
        if branch not in matchers:
            initialize_weights(branch, project / "checkpoints/lightglue")
            matchers[branch] = LightGlue(features=branch,flash=False,mp=False).eval().cuda()
        with ExitStack() as stack:
            caches = [stack.enter_context(h5py.File(origin, "r"))]
            if src and (src/"new_descriptors.h5").is_file():
                caches.append(stack.enter_context(h5py.File(src/"new_descriptors.h5","r")))
            pictures, points, inputs = [], [], []
            for ix in (a,b):
                h = next(item for item in caches if item["done"][ix])
                n = min(int(h["counts"][ix]),cap)
                xy = h["coords"][ix,:n]
                wh = h["sizes"][ix]
                image, _ = image_variant(raw / image_rows.loc[ix,"path"],variant)
                assert tuple(wh) == image.shape[1::-1]
                pictures.append(Image.fromarray(image))
                points.append(xy)
                inputs.append({name:torch.as_tensor(data,device="cuda",dtype=torch.float32)[None]
                               for name,data in (("keypoints",xy),("descriptors",h["descriptors"][ix,:n]),("image_size",wh))})
        with torch.inference_mode():
            match = matchers[branch]({"image0": inputs[0],"image1":inputs[1]})
        pairs = match["matches"][0].cpu().numpy()
        confidence = match["scores"][0].cpu().numpy()
        top_pairs = pairs[np.argsort(-confidence, kind="stable")[:18]]
        panel = np.full((255, 736, 3), 244, dtype=np.uint8)
        displayed = []
        for col,(im, xy) in enumerate(zip(pictures,points)):
            small = ImageOps.contain(im, (360,255))
            dx,dy = col*368+(368-small.width)//2, (255-small.height)//2
            panel[dy:dy+small.height,dx:dx+small.width] = np.asarray(small)
            displayed.append(xy * [small.width/im.width, small.height/im.height] + [dx,dy])
        details = f"{branch.upper()} | cached: {int(row.matches)} matches, {int(row.affine_inliers)} affine inliers"
        rendered.append((title,details,panel,displayed,top_pairs))
        figures.setdefault("qualitative", []).append({"case":title, "row_indices":[a,b], "variant":variant,
            "cached_matches":int(row.matches),"cached_affine_inliers":int(row.affine_inliers),
            "rendered_matches":int(len(pairs)),"branch":branch,
            "source":"Identity-disjoint Confirm" if src else "Unlabeled official lizard queries"})
    fig, axes = plt.subplots(3,2,figsize=(11.6,6.8),layout="constrained")
    for i, (ax, (title, details, panel, points, pairs)) in enumerate(zip(axes.ravel(),rendered)):
        ax.imshow(panel)
        ax.set_title(f"({chr(97+i)}) {title}", loc="left", fontweight="bold", fontsize=12)
        ax.axis("off")
        ax.text(0,-.05,details,transform=ax.transAxes,fontsize=9,va="top")
        for (j,k),color in zip(pairs,np.resize(np.array(["#21F3DD","#F9DA6F","#B9F6CA"]),len(pairs))):
            v,w = points[0][j],points[1][k]
            ax.plot([v[0],w[0]],[v[1],w[1]],color=color,lw=.75,alpha=.78)
            ax.scatter([v[0],w[0]],[v[1],w[1]],s=4,c=color)
    save(fig,out,"matches",vector=False)
    for i, row in enumerate(rendered):
        fig, ax = plt.subplots(figsize=(5.1,2.08),layout="constrained")
        title,_,panel,points,pairs=row
        ax.imshow(panel)
        ax.axis("off")
        for j,k in pairs:
            v,w=points[0][j],points[1][k]
            ax.plot([v[0],w[0]],[v[1],w[1]],color="#21F3DD",lw=.65)
        save(fig,out,f"case_{i+1}",vector=False)

def overview(raw, out, examples):
    metadata = pd.read_csv(raw / "metadata.csv")
    example_rows = [examples[4]["row_indices"][1], *(case["row_indices"][0] for case in examples[1:4])]
    thumbnails = [raw / metadata.loc[index, "path"] for index in example_rows]
    fig, axes = plt.subplots(1, 4, figsize=(10.6, 2.2), layout="constrained")
    for ax, file, species in zip(axes, thumbnails, SHORT):
        with Image.open(file) as image:
            ax.imshow(ImageOps.pad(image.convert("RGB"),(525,360),color="#E9EFF5"))
        ax.axis("off")
        ax.set_title(species,fontweight="bold")
    save(fig,out,"overview",vector=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--output", default=Path(__file__).parent/"figures", type=Path)
    parser.add_argument("--refresh-match-panels", action="store_true",
                        help="Regenerate match overlays from descriptors and pinned weights")
    a=parser.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    facts={}
    charts(a.project, a.raw, a.output, facts)
    diagram(a.output)
    if a.refresh_match_panels:
        local_cases(a.project, a.output, a.raw, facts)
    else:
        # Match panels are already rendered and can be reused without a GPU.
        bundled = Path(__file__).parent / "figures"
        snapshot = load_json(bundled / "figure_data.json")
        if a.output.resolve() != bundled.resolve():
            for name in ("matches.png", *(f"case_{i}.png" for i in range(1, 7))):
                copyfile(bundled / name, a.output / name)
        facts["qualitative"] = snapshot["qualitative"]
        for case in facts["qualitative"]:
            case["source"] = ("Unlabeled official lizard queries" if case["case"] == "Horned lizard / unlabeled"
                              else "Identity-disjoint Confirm")
    overview(a.raw, a.output, facts["qualitative"])
    root=artifact_dir(a.project, "release_evaluation")
    screen=root/"official_submission_result.png"
    assert sha256_file(screen)==load_json(root/"official_submission_result.json")["evidence"]["sha256"]
    (a.output/"kaggle_actual.png").write_bytes(screen.read_bytes())
    store_json(a.output/"figure_data.json",facts)

if __name__=="__main__":
    main()
