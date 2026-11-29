"""Package frozen model parameters, exact candidate plans, and upstream weight provenance."""
import argparse
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from artifact_layout import artifact_dir
from global_embeddings import load_json, sha256_file, store_json
from candidate_graph import candidate_keys, components, descriptor_path, edge_frame
from infer_baseline import done_rows, official_nodes
from complete_local_matches import setup

ROOT = Path(__file__).resolve().parents[1]


def make_models(project, raw, out):
    release_dir = artifact_dir(project, "release_evaluation")
    frozen_path = release_dir / "frozen_config.json"
    frozen = load_json(frozen_path)
    receipt = load_json(release_dir / "confirm/results.json")
    if sha256_file(frozen_path) != receipt["frozen_sha256"]:
        raise ValueError("Confirmed release evaluation model has changed")
    config, _, _, baseline_config, cache, _, hashes = setup(project)
    root = out / "final_models"
    root.mkdir(parents=True, exist_ok=True)
    candidates = root / "candidates"
    candidates.mkdir(exist_ok=True)
    routes = {}
    manifest = {"release_freeze_sha256": sha256_file(frozen_path), "embedding_sha256": hashes,
                "dino_rows_sha256": sha256_file(artifact_dir(project, "identity_benchmark") / "dinov2/official_only/rows.csv"),
                "metadata_sha256": sha256_file(raw/"metadata.csv"), "mega_query_parts": {}, "routes": routes}

    def branch(method, variant, cap, files):
        return {"method":method,"variant":variant,"cap":cap,
                "files": {str(file.relative_to(project)):sha256_file(file) for file in files}}

    def benchmark_match_files(species, variant, method):
        return sorted((artifact_dir(project, "identity_benchmark") / "pair_benchmark/official_only"/species/variant/method).glob("part_*.csv.gz"))

    def store_route(species, build, score, images, edges, local):
        path = candidates / f"{species}.csv"
        edges.to_csv(path,index=False,lineterminator="\n")
        gallery = images.loc[images.role.eq("gallery"),"image_index"].astype(int).tolist()
        routes[species] = {"method":build["method"],"threshold":build["threshold"],"scoring":score,"gallery":gallery,
                           "candidate_plan":build["candidate_plan"],"candidate_file":str(path.relative_to(root)),
                           "candidate_sha256":sha256_file(path),"branches":local}

    for encoder in ("Mega-T","Mega-L"):
        folder = release_dir/"official/global"/encoder
        manifest["mega_query_parts"][encoder] = {
            file.name:sha256_file(file) for file in sorted(folder.glob("part_*.npz"))}
    for species in ("LynxID2025","SeaTurtleID2022"):
        if not receipt["species"][species]["adopt_challenger"]:
            raise ValueError(f"Expected a released route for {species}")
        saved = frozen["species"][species]
        build = saved["builds"]["challenger"]
        score = saved["scoring_model_payloads"][build["scoring_model"]]
        if score["type"] == "lightgbm":
            model = release_dir/"models"/species/score["booster"]
            if sha256_file(model) != score["booster_sha256"]:
                raise ValueError("Booster differs from frozen checksum")
            shutil.copyfile(model,root/score["booster"])
        local = []
        for method in score["local_methods"]:
            loc = release_dir/"official/matches"/species/method
            job = load_json(loc/"job.json")
            local.append(branch(method,job["variant"],job["cap"],[loc/"complete.csv.gz"]))
        rows = official_nodes(cache,species,[np.zeros(len(cache.rows),dtype=bool)],
                              {"reference_per_identity":config["max_references_per_id"]})
        edges = pd.read_csv(release_dir/"official/candidates"/species/"challenger.csv")
        store_route(species,build,score,rows,edges,local)

    sal = "SalamanderID2025"
    saved = baseline_config["species"][sal]
    case = saved["graph_case"]
    _, choices = cache.baseline_choices(sal)
    weight, local_specs = components(choices,case["model"])
    rules = baseline_config["config"]
    rows = official_nodes(cache,sal,[done_rows(descriptor_path(cache,sal,choice)) for choice,_ in local_specs],
                          rules["inference"])
    edges = edge_frame(candidate_keys(rows,cache.unit,general=rules["turtle_top_k"][0],
                                      cross=rules["cross_view_top_k"][int(saved["extend_candidates"])],
                                      references=rules["gallery_top_k"]))
    local = []
    models = []
    for choice, w in local_specs:
        method, variant, cap = (choice[key] for key in ("method","variant","keypoint_cap"))
        work = artifact_dir(project, "candidate_ablation") / "official_only_v1/inference/work"/sal/method
        files = benchmark_match_files(sal,variant,method) + sorted(work.glob("part_*.csv.gz"))
        local.append(branch(method,variant,cap,files))
        models.append({"method":method,"weight":w,"calibration":choice})
    build = {"method":case["clustering"],"threshold":case["threshold"],"candidate_plan":"baseline submission DINO Top-5 + cross-view Top-2 + gallery"}
    score = {"type":"fixed","globals":{"DINOv2":1.},"global_weight":weight,"global_calibrator":choices["dinov2"],
             "locals":models}
    store_route(sal,build,score,rows,edges,local)

    texas = "TexasHornedLizards"
    data = cache.audit[cache.audit.dataset.eq(texas)].reset_index()
    data["role"] = "query"
    specs = load_json(artifact_dir(project, "graph_ablation") / "official_only_v1/texas/summary.json")["reference_config"]
    indices = data.image_index.to_numpy()
    a,b = np.triu_indices(len(indices),1)
    edges = pd.DataFrame({"a":indices[a],"b":indices[b]})
    build = {"method":specs["clustering"],"threshold":specs["threshold"],"candidate_plan":"all pairs"}
    score = {"type":"texas_affine","support_count":cache.options["texas"]["support_count"], "fitted_parameters":False}
    store_route(texas,build,score,data,edges,[branch("aliked","raw",1024,benchmark_match_files(texas,"raw","aliked"))])
    store_json(root/"registry.json",manifest)
    (root/"README.md").write_text(
        "# Final model bundle\n\n"
        "Unzip this archive and point `scripts/replay_submission.py replay --models` at this directory. "
        "The registry includes the exact 25-feature Lynx Logistic coefficients and scaler, Sea Turtle's "
        "42-feature LightGBM binary scorer in `lgbm.txt`, the retained Salamander DINOv2 and ALIKED isotonic "
        "calibrators, and the fixed unlabeled Texas rule. It also stores the released candidate keys, gallery "
        "row indices, feature order, graph thresholds, and SHA-256 fingerprints for the frozen caches. "
        "Only the final turtle booster is included. Third-party weights are downloaded separately.\n",
        encoding="utf-8")
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (root/"SHA256SUMS").write_text("".join(f"{sha256_file(p)}  {p.relative_to(root)}\n" for p in files),encoding="utf-8")
    archive = out/"AnimalCLEF2026_FinalModels.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=9) as z:
        for file in [*files,root/"SHA256SUMS"]:
            z.write(file, file.relative_to(out))
    print(archive,sha256_file(archive))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",required=True,type=Path)
    p.add_argument("--raw",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    make_models(a.project,a.raw,a.out)
