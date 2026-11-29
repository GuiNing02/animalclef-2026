"""Compare frozen embeddings on matched Fit and Calib cohorts with fixed graph settings."""

import argparse
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import identity_evaluation
from dataset_workflow import positive_cross_strata, top_indices
from artifact_layout import artifact_dir
from global_embeddings import load_json, sha256_file, store_json
from benchmark_graphs import Evidence, BenchmarkCache
from graph_ablation import evaluate_graph
from candidate_graph import KEYS, LYNX, SALAMANDER, TURTLE, candidate_keys, components


ROOT = Path(__file__).resolve().parents[1]
SPECIES = (LYNX, SALAMANDER, TURTLE)


def aligned_embeddings(project, embedding_dir, match_cache):
    full = {}
    feature_hashes = {}
    for key, folder in (("T", embedding_dir / "features/T"), ("L", embedding_dir / "features/L")):
        manifest = load_json(folder / "manifest.json")
        for file, digest in manifest["merged_files"].items():
            if sha256_file(folder / file) != digest:
                raise ValueError(f"Broken feature cache: {folder / file}")
        rows = pd.read_csv(folder / "rows.csv", keep_default_na=False)
        expected = match_cache.rows[match_cache.rows.split.eq("train")].reset_index(drop=True)
        if not rows.equals(expected):
            raise ValueError("MegaDescriptor row alignment differs from DINOv2")
        features = np.load(folder / "embeddings_l2.npy", mmap_mode="r", allow_pickle=False)
        if not np.allclose(np.linalg.norm(features, axis=1), 1., atol=1e-5):
            raise ValueError("Non-normalized features")
        unit = np.zeros((len(match_cache.rows), manifest["dimension"]), dtype=np.float32)
        unit[rows.image_index] = features
        full[key] = unit
        feature_hashes[key] = manifest["merged_files"]["embeddings_l2.npy"]
    feature_hashes["DINOv2"] = match_cache.digests["dinov2/official_only/embeddings_l2.npy"]
    return {"DINOv2": match_cache.unit, "Mega-T": full["T"], "Mega-L": full["L"]}, feature_hashes


def fixed_components(cache, project, species, role_choices):
    main = [(choice, weight) for choice, weight in role_choices]
    extra = []
    for method in ("aliked", "disk"):
        if any(choice["method"] == method for choice, _ in main):
            continue
        variant = "salamander_spots" if species == SALAMANDER else "raw"
        extra.append(({"method": method, "variant": variant, "keypoint_cap": 512 if variant != "raw" else 1024}, 0.))
    result = []
    for choice, weight in main + extra:
        method = choice["method"]
        variant = choice["variant"]
        cap = choice["keypoint_cap"]
        cached = cache.matches(species, variant, method)
        cached = cached[cached.cap.eq(cap)].copy()
        # Calib additions from candidate ablation remain eligible only by this round's own identity partition.
        baseline_match_dir = artifact_dir(project, "candidate_ablation") / "official_only_v1/pair_benchmark/calib" / species
        extras = []
        for path in sorted(baseline_match_dir.glob(f"*/{method}/part_*.csv.gz")):
            facts = load_json(path.with_suffix(".json"))
            if facts["variant"] != variant:
                continue
            supplement = pd.read_csv(path)
            extras.append(supplement[supplement.cap.eq(cap)])
        if extras:
            cached = pd.concat([cached, *extras], ignore_index=True).drop_duplicates(KEYS)
        h5_file = cache.root / "local_features" / cache.scope / species / variant / (method + ".h5")
        with h5py.File(h5_file, "r") as file:
            descriptors = file["done"][:]
        result.append((choice, weight, cached, descriptors))
    return result


def partition_view(images, local_ready, limit, rng, *, gallery):
    chunks = []
    for _, group in images.groupby("identity", sort=True):
        group = group.copy()
        group["local_ready"] = local_ready[group.image_index]
        group = group.sort_values(["local_ready", "date", "image_index"], ascending=[False, True, True])
        group = group.drop_duplicates("sha256")
        # Retain one image from each recorded orientation before filling the budget.
        first = group[~group.orientation.isin(("", "unknown"))].drop_duplicates("orientation")
        keep = pd.concat([first, group.loc[~group.index.isin(first.index)]]).head(limit).drop(columns="local_ready")
        chunks.append(keep)
    result = pd.concat(chunks).sort_values("image_index").reset_index(drop=True)
    result["role"] = "query"
    result["known"] = False
    if gallery:
        counts = result.identity.value_counts()
        choices = sorted(counts[counts.gt(1)].index)
        known = set(rng.choice(choices, size=len(choices)//2, replace=False))
        result["known"] = result.identity.isin(known)
        for identity, group in result[result.known].groupby("identity", sort=True):
            ready = local_ready[group.image_index]
            sort_idx = group.assign(ready=ready).sort_values(["ready", "date", "image_index"],
                                                             ascending=[False, True, True]).index
            result.loc[sort_idx[:min(2, len(group)-1)], "role"] = "gallery"
    return result


def similarities(embeddings, images):
    rows = images.image_index.to_numpy()
    return {key: np.clip(unit[rows] @ unit[rows].T, -1, 1) for key, unit in embeddings.items()}


def pairs_for_round(images, matrices, dino, species, options, rng):
    index = images.image_index.to_numpy()
    identity = images.identity.to_numpy()
    count = len(images)
    same = identity[:, None] == identity[None, :]
    positive = {
        tuple(sorted((int(a), int(b))))
        for _, group in images.groupby("identity")
        for a, b in positive_cross_strata(group, options["fit_positive_pairs_per_identity"], rng)
    }
    hard = set()
    limit = options["fit_hard_negatives_per_embedding"]
    for matrix in matrices.values():
        available = np.where(same, -np.inf, matrix)
        for a, neighbors in enumerate(top_indices(available, limit)):
            hard.update(tuple(sorted((int(index[a]), int(index[b]))))
                        for b in neighbors if np.isfinite(available[a, b]))
    want = options["comparison_random_negative_ratio"] * len(positive)
    random = set()
    for _ in range(max(100, want * 15)):
        if len(random) >= want:
            break
        a, b = rng.integers(count, size=2)
        if not same[a, b]:
            pair = tuple(sorted((int(index[a]), int(index[b]))))
            if pair not in hard:
                random.add(pair)
    graph = candidate_keys(images, dino, general=options["candidate_local_k"],
                           cross=options["salamander_cross_k"] if species == SALAMANDER else 0,
                           references=options["reference_top_k"])
    table = pd.DataFrame(sorted(positive | hard | random | graph), columns=KEYS, dtype=np.int64)
    lookup = images.set_index("image_index")
    table["same_id"] = table.a.map(lookup.identity).eq(table.b.map(lookup.identity))
    table["orientation_a"] = table.a.map(lookup.orientation)
    table["orientation_b"] = table.b.map(lookup.orientation)
    listing = list(table[KEYS].itertuples(index=False, name=None))
    table["pair_sample"] = ["positive" if k in positive else "hard_negative" if k in hard
                            else "random_negative" if k in random else "" for k in listing]
    table["graph_candidate"] = [key in graph for key in listing]
    return table


def retrieval(matrix, images, species, top_k):
    query = np.flatnonzero(images.role.eq("query").to_numpy() & images.known.to_numpy())
    gallery = np.flatnonzero(images.role.eq("gallery").to_numpy())
    affinity = matrix[np.ix_(query, gallery)]
    ids = images.identity.to_numpy()
    pose = images.orientation.to_numpy()
    truth = ids[query, None] == ids[gallery][None, :]
    result = {}

    def score(eligibility, cohort):
        score_matrix = np.where(eligibility[cohort], affinity[cohort], -np.inf)
        ordered = np.argsort(-score_matrix, axis=1, kind="stable")[:, :top_k]
        match = np.take_along_axis((truth & eligibility)[cohort], ordered, axis=1)
        hits = {"queries": int(cohort.sum())}
        for k in (1, 5, 50):
            hits[f"top{k}"] = float(match[:, :k].any(axis=1).mean()) if len(match) else None
        n = int((truth & eligibility)[cohort].sum())
        hits["positive_gallery_pairs"] = n
        hits["positive_pair_coverage_top5"] = float(match[:, :5].sum() / n) if n else None
        return hits

    result["known"] = score(np.ones_like(truth, dtype=bool), np.ones(len(query), dtype=bool))
    if species in (LYNX, SALAMANDER):
        a, b = pose[query, None], pose[gallery][None, :]
        if species == LYNX:
            cross = ((a == "left") & (b == "right")) | ((a == "right") & (b == "left"))
        else:
            cross = ((a == "top") & np.isin(b, ("left", "right"))) | ((b == "top") & np.isin(a, ("left", "right")))
        result["cross_view"] = score(cross, (cross & truth).any(axis=1))
    return result


def with_cosine(pair_rows, view, matrix):
    return pair_rows.assign(cosine=matrix[view["a"], view["b"]].astype(float))


def local_scores(fit_full, calib_pairs, calib_problem, sources):
    local = np.zeros_like(calib_problem["cosine"], dtype=float)
    sample_local = np.zeros(len(calib_pairs), dtype=float)
    fitted = []
    fit_id = fit_full.set_index("image_index").identity
    for choice, weight, table, _ in sources:
        if not weight:
            continue
        train = table[table.a.isin(fit_id.index) & table.b.isin(fit_id.index)].copy()
        train["same_id"] = train.a.map(fit_id).eq(train.b.map(fit_id))
        train["pair_sample"] = "cached_fit"
        model, params = identity_evaluation.fit_calibration(train, choice["geometry"], choice["calibrator"])
        attached = calib_pairs.merge(table, on=KEYS, how="left", validate="one_to_one")
        present = attached.matches.notna().to_numpy()
        graph_evidence = present & calib_problem["graph"]
        scores = np.zeros(len(calib_pairs), dtype=float)
        scores[present] = model(attached[present])
        local += weight * identity_evaluation.local_matrix(calib_problem, scores)
        sample_local += weight * scores
        fitted.append({"method": choice["method"], "variant": choice["variant"], "fit_cached_pairs": len(train),
                       "calib_pairs_with_cached_match": int(present.sum()),
                       "calib_graph_edges_with_cached_match": int(graph_evidence.sum()), "parameters": params})
    return local, sample_local, fitted


def scores_per_species(cache, project, output, species, spec, arrays, split, baseline_config):
    _, old = cache.baseline_choices(species)
    chosen = baseline_config["species"][species]["recommended_case"]
    case = {**chosen, "model": "controlled"}
    w, source_spec = components(old, chosen["model"])
    sources = fixed_components(cache, project, species, source_spec)
    local_ready = np.logical_and.reduce([mask for _, weight, _, mask in sources if weight])
    rng = np.random.default_rng(spec["partition_seed"] + sum(map(ord, species)))
    raw_fit = split[split.partition.eq("fit")]
    images = {
        "fit": partition_view(raw_fit, local_ready, spec["images_per_identity"], rng, gallery=False),
        "calib": partition_view(split[split.partition.eq("calib")], local_ready, spec["images_per_identity"], rng, gallery=True),
    }
    matrix = {part: similarities(arrays, group) for part, group in images.items()}
    pairs = {part: pairs_for_round(images[part], matrix[part], arrays["DINOv2"], species, spec, rng)
             for part in images}
    views = {part: identity_evaluation.world(images[part], pairs[part], arrays["DINOv2"]) for part in images}
    for part in images:
        group = output / species / part
        group.mkdir(parents=True)
        images[part].to_csv(group / "images.csv", index=False)
        pairs[part].to_csv(group / "pairs.csv", index=False)

    local, local_pair_scores, local_models = local_scores(raw_fit, pairs["calib"], views["calib"], sources)
    trials = {}
    labels = ("DINOv2", "Mega-T", "Mega-L", "DINOv2+Mega-T", "DINOv2+Mega-L")
    for label in labels:
        composed = label.split("+")
        value = {role: sum(m[key] for key in composed) / len(composed) for role, m in matrix.items()}
        fit = with_cosine(pairs["fit"], views["fit"], value["fit"])
        # All encoders use the same calibrated probability definition and fixed legacy clustering.
        predict, params = identity_evaluation.fit_calibration(fit, "dino", "logistic")
        evaluation = with_cosine(pairs["calib"], views["calib"], value["calib"])
        probabilities = predict(evaluation)
        dense = predict(None, value["calib"]).reshape(value["calib"].shape)
        for fused in (False, True):
            label_name = label + (" + baseline-local" if fused else "")
            final_matrix = w * dense + local if fused else dense
            pair_probabilities = w * probabilities + local_pair_scores if fused else probabilities
            evidence = Evidence(final_matrix, pair_probabilities)
            metrics, _ = evaluate_graph(images["calib"], pairs["calib"], views["calib"], evidence, case)
            trials[label_name] = {"global": label, "baseline_local_fusion": fused,
                                  "fit_parameters": params, "clustering": metrics,
                                  "retrieval": retrieval(final_matrix, images["calib"], species, spec["retrieval_k"])}
    return {
        "trials": trials, "fixed_clustering": chosen, "baseline_global_weight": w, "local_models": local_models,
        "calib_graph_candidates": int(pairs["calib"].graph_candidate.sum()),
        "partition_sizes": {p: {"images": len(images[p]), "identities": images[p].identity.nunique(),
                                 "pairs": len(pairs[p]), "pair_sample_counts": pairs[p].pair_sample.value_counts().to_dict()}
                            for p in images},
    }


def round_one(project):
    started = perf_counter()
    embedding_dir = artifact_dir(project, "embedding_benchmark")
    output = embedding_dir / "round1"
    if output.exists():
        raise FileExistsError(output)
    spec = load_json(ROOT / "configs/embedding_benchmark.json")
    baseline_config = load_json(artifact_dir(project, "graph_ablation") / "official_only_v1/frozen_config.json")
    candidate_config = load_json(artifact_dir(project, "candidate_ablation") / "official_only_v1/frozen_config.json")
    if any(s["extend_candidates"] for s in candidate_config["species"].values()):
        raise ValueError("Round one assumes the recorded baseline submission candidate settings")
    cache = BenchmarkCache(artifact_dir(project, "identity_benchmark"), baseline_config["options"])
    arrays, hashes = aligned_embeddings(project, embedding_dir, cache)
    assignment = embedding_dir / "splits/assignments.csv"
    split_meta = load_json(embedding_dir / "splits/manifest.json")
    if sha256_file(assignment) != split_meta["assignments_sha256"]:
        raise ValueError("Identity split changed")
    split = pd.read_csv(assignment, keep_default_na=False)
    # Keep Confirm unopened by the evaluators until final selection.
    dev = split[split.partition.isin(("fit", "calib"))]
    if dev.groupby("identity").partition.nunique().max() != 1:
        raise ValueError("Fit and Calib identities overlap")
    output.mkdir()
    combined = {}
    for species in SPECIES:
        combined[species] = scores_per_species(cache, project, output, species, spec, arrays,
                                               dev[dev.dataset.eq(species)], baseline_config)
        row = combined[species]
        print(species, "candidate cache coverage:", [(m["method"], m["calib_graph_edges_with_cached_match"])
                                                     for m in row["local_models"]], "/", row["calib_graph_candidates"])
        print(species, [(key, round(value["clustering"]["scores"]["mixed_query"]["clustering"]["ari"], 4))
                        for key, value in row["trials"].items()], flush=True)
    store_json(output / "summary.json", {
        "fit_calib_only": True, "confirm_scored": False, "official_test_used": False, "species": combined,
        "texas": {"supervised_metrics": None, "status": "no public training identities, official inference deferred"},
        "embedding_sha256": hashes, "split_sha256": split_meta["assignments_sha256"],
        "decision_scope": "Controlled encoder comparison; baseline submission local topology and frozen clustering. "
                          "All calibrators refit on new Fit identities. Absent local evidence is zero for this baseline.",
        "wall_seconds": perf_counter() - started,
    })


def raw_review(project):
    """Measure encoder retrieval without an unconstrained calibration changing the order."""
    embedding_dir = artifact_dir(project, "embedding_benchmark")
    source = embedding_dir / "round1"
    first = load_json(source / "summary.json")
    target = source / "raw_cosine_review.json"
    if target.exists():
        raise FileExistsError(target)
    opts = load_json(ROOT / "configs/embedding_benchmark.json")
    baseline = load_json(artifact_dir(project, "graph_ablation") / "official_only_v1/frozen_config.json")
    cache = BenchmarkCache(artifact_dir(project, "identity_benchmark"), baseline["options"])
    arrays, hashes = aligned_embeddings(project, embedding_dir, cache)
    if hashes != first["embedding_sha256"]:
        raise ValueError("The retrieval review must use the round-one features")
    result = {}
    for species in SPECIES:
        images = pd.read_csv(source / species / "calib/images.csv", keep_default_na=False)
        pairs = pd.read_csv(source / species / "calib/pairs.csv", keep_default_na=False)
        problem = identity_evaluation.world(images, pairs, arrays["DINOv2"])
        matrices = similarities(arrays, images)
        ids = images.identity.to_numpy()
        nodes = np.flatnonzero(problem["query"])
        positives = np.triu(ids[nodes, None] == ids[nodes][None, :], 1)
        a, b = problem["a"], problem["b"]
        sample = pairs.pair_sample.ne("").to_numpy() & problem["query"][a] & problem["query"][b]
        truth = pairs.same_id.to_numpy()[sample]
        item = {}
        for name, trial in first["species"][species]["trials"].items():
            if trial["baseline_local_fusion"]:
                continue
            keys = name.split("+")
            matrix = sum(matrices[key] for key in keys) / len(keys)
            known = retrieval(matrix, images, species, opts["retrieval_k"])
            scores = matrix[a[sample], b[sample]]
            shortlist = matrix[np.ix_(nodes, nodes)].copy()
            np.fill_diagonal(shortlist, -np.inf)
            directed = np.zeros_like(shortlist, dtype=bool)
            candidates = top_indices(shortlist, min(opts["candidate_local_k"], len(nodes) - 1))
            directed[np.arange(len(nodes))[:, None], candidates] = True
            coverage = (positives & (directed | directed.T)).sum()
            item[name] = {
                "retrieval": known, "query_pair_roc_auc": float(roc_auc_score(truth, scores)),
                "query_pair_ap": float(average_precision_score(truth, scores)),
                "query_top5_covered_positive_pairs": int(coverage),
                "all_positive_query_pairs": int(positives.sum()),
                "calibrated_slope": trial["fit_parameters"]["parameters"]["coef"][0],
            }
        result[species] = item
        print(species, [(key, round(row["retrieval"]["known"]["top1"], 4)) for key, row in item.items()])
    store_json(target, {"species": result, "scope": "Calib only, raw cosine before fitted probability",
                        "round1_sha256": sha256_file(source / "summary.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--raw-review", action="store_true", help="Report ranking directly from cosine similarity")
    args = parser.parse_args()
    task = raw_review if args.raw_review else round_one
    task(args.project)
