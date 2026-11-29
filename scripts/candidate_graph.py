"""Construct and evaluate candidate extensions to the baseline graph."""

from pathlib import Path

import numpy as np
import pandas as pd

import identity_evaluation
from dataset_workflow import top_indices
from global_embeddings import load_json, sha256_file
from local_matching import match_pairs
from benchmark_graphs import Evidence, replay_calibrator
from graph_ablation import ari, evaluate_graph


SALAMANDER = "SalamanderID2025"
TURTLE = "SeaTurtleID2022"
LYNX = "LynxID2025"
TEXAS = "TexasHornedLizards"
KEYS = ["a", "b"]


def keys(table):
    return set(table[KEYS].itertuples(index=False, name=None))


def edge_frame(edges):
    return pd.DataFrame(sorted(edges), columns=KEYS, dtype=np.int64)


def candidate_keys(images, unit, *, general=0, cross=0, references=0):
    """Use only DINO cosine, observed pose and known gallery membership."""
    idx = images.image_index.to_numpy()
    gallery = images.role.eq("gallery").to_numpy()
    orient = images.orientation.to_numpy()
    normalized = unit[idx]
    similarity = normalized @ normalized.T
    np.fill_diagonal(similarity, -np.inf)
    edges = set()

    def add(grid, rows, cols, count):
        for i, neighbors in zip(rows, top_indices(grid, count)):
            for j in cols[neighbors]:
                if i != j and not (gallery[i] and gallery[j]) and np.isfinite(similarity[i, j]):
                    edges.add(tuple(sorted((int(idx[i]), int(idx[j])))))

    all_rows = np.arange(len(idx))
    if general:
        add(similarity, all_rows, all_rows, general)
    if cross:
        allowed = (orient[:, None] != orient[None, :]) & (orient[:, None] != "") & (orient[None, :] != "")
        cross_scores = np.where(allowed, similarity, -np.inf)
        for i, neighbors in enumerate(top_indices(cross_scores, cross)):
            for j in neighbors[np.isfinite(cross_scores[i, neighbors])]:
                if not (gallery[i] and gallery[j]):
                    edges.add(tuple(sorted((int(idx[i]), int(idx[j])))))
    if references and gallery.any():
        queries = np.flatnonzero(~gallery)
        refs = np.flatnonzero(gallery)
        add(similarity[np.ix_(queries, refs)], queries, refs, references)
    return edges


def extension(images, pairs, unit, species, options):
    if species == SALAMANDER:
        expanded = candidate_keys(images, unit, cross=options["cross_view_top_k"][1])
    elif species == TURTLE:
        expanded = candidate_keys(images, unit, general=options["turtle_top_k"][1])
    else:
        raise ValueError(f"No candidate extension defined for {species}")
    return edge_frame(expanded - keys(pairs[pairs.graph_candidate]))


def components(choices, name):
    chosen = choices[name]
    if "component_runs" in chosen:
        weights = chosen["weights"]
        return weights["dinov2"], [(choices[method], weights[method]) for method in chosen["component_runs"]]
    return chosen["global_weight"], [(chosen, 1 - chosen["global_weight"])]


def descriptor_path(cache, species, choice):
    return cache.root / "local_features" / cache.scope / species / choice["variant"] / (choice["method"] + ".h5")


def check_descriptor(cache, species, choice, checkpoints):
    path = descriptor_path(cache, species, choice)
    manifest = load_json(cache.track(path.with_suffix(".json").relative_to(cache.root)))
    weights = load_json(checkpoints / "weights.json")
    if (not path.is_file() or manifest["code"] != weights["source_commit"]
            or manifest["weights"] != weights["methods"][choice["method"]] or not manifest["fp32"]
            or choice["keypoint_cap"] > manifest["max_points"]):
        raise ValueError(f"Incompatible descriptor cache: {path}")
    return path


def stats_for_edges(cache, target, checkpoints, species, choice, edges):
    """Match just the keys not covered by previously saved identity benchmark results."""
    if edges.empty:
        return pd.DataFrame(columns=KEYS), None
    method, variant, cap = choice["method"], choice["variant"], choice["keypoint_cap"]
    table = cache.matches(species, variant, method)
    recorded = edges.merge(table[table.cap.eq(cap)], on=KEYS, how="left", validate="one_to_one")
    missing = recorded.loc[recorded.matches.isna(), KEYS]
    info = None
    if not missing.empty:
        target.mkdir(parents=True, exist_ok=True)
        match_file = match_pairs(cache.options, cache.rows, missing, method, species, variant, 0, 1, [cap],
                                 descriptor_cache=check_descriptor(cache, species, choice, checkpoints),
                                 output_directory=target, checkpoint_root=checkpoints)
        fresh = pd.read_csv(match_file)
        if keys(fresh) != keys(missing) or not fresh.cap.eq(cap).all():
            raise ValueError(f"New match stats do not cover the planned rows: {match_file}")
        info = dict(load_json(match_file.with_suffix(".json")), path=str(match_file), sha256=sha256_file(match_file))
        recorded = pd.concat([recorded[recorded.matches.notna()], fresh], ignore_index=True)
    return recorded, info


def pair_frame(images, edges):
    pairs = edges.copy()
    indexed = images.set_index("image_index")
    identities = indexed.identity
    pairs["same_id"] = pairs.a.map(identities).eq(pairs.b.map(identities)) & pairs.a.map(identities).ne("")
    pairs["orientation_a"] = pairs.a.map(indexed.orientation)
    pairs["orientation_b"] = pairs.b.map(indexed.orientation)
    pairs["pair_sample"] = ""
    pairs["graph_candidate"] = True
    return pairs


def augmented_graph(cache, species, images, pairs, choices, case, new_edges, target, checkpoints):
    problem = identity_evaluation.world(images, pairs, cache.unit)
    evidence = cache.evidence(species, case["model"], choices, problem, pairs)
    base, predictions = evaluate_graph(images, pairs, problem, evidence, case)
    if new_edges.empty:
        return base, base, predictions, []

    extra_rows = pair_frame(images, new_edges)
    mapping = pd.Series(np.arange(len(images)), index=images.image_index)
    a, b = new_edges.a.map(mapping).to_numpy(), new_edges.b.map(mapping).to_numpy()
    matrix = evidence.matrix.copy()
    _, local = components(choices, case["model"])
    resources = []
    for choice, weight in local:
        stats, info = stats_for_edges(cache, target / choice["method"], checkpoints, species, choice, new_edges)
        fields = extra_rows.merge(stats, on=KEYS, how="left", validate="one_to_one")
        if fields.matches.isna().any():
            raise ValueError(f"Missing candidate evidence for {species}/{choice['method']}")
        probability = replay_calibrator(choice, fields)
        matrix[a, b] += weight * probability
        matrix[b, a] += weight * probability
        resources.append({
            "method": choice["method"], "new_graph_edges": len(new_edges),
            "reused_pair_stats": len(new_edges) - (info["completed"] if info else 0), "match": info,
        })

    original_keys = keys(pairs)
    appended = extra_rows.loc[[pair not in original_keys for pair in extra_rows[KEYS].itertuples(index=False, name=None)]]
    plan = pd.concat([pairs, appended], ignore_index=True)
    extras = keys(new_edges)
    plan["graph_candidate"] |= np.fromiter(
        (pair in extras for pair in plan[KEYS].itertuples(index=False, name=None)), dtype=bool, count=len(plan),
    )
    expanded = identity_evaluation.world(images, plan, cache.unit)
    expanded_evidence = Evidence(matrix, np.pad(evidence.pair_scores, (0, len(appended))))
    result, predictions = evaluate_graph(images, plan, expanded, expanded_evidence, case)
    return base, result, predictions, resources


def accepts(original, candidate, guards, *, recall=False):
    first = original["scores"]["mixed_query"]["clustering"]
    second = candidate["scores"]["mixed_query"]["clustering"]
    checks = {
        "mixed_ari": ari(candidate) - ari(original) >= guards["min_mixed_ari_gain"] - 1e-12,
        "known_ari": ari(candidate, "known_query") >= ari(original, "known_query") - guards["max_subgroup_ari_loss"],
        "unknown_ari": ari(candidate, "unknown_query") >= ari(original, "unknown_query") - guards["max_subgroup_ari_loss"],
        "false_merges": second["false_merge_pairs"] <= first["false_merge_pairs"] + guards["max_extra_false_merges"],
    }
    if recall:
        checks["fewer_false_splits"] = second["false_split_pairs"] < first["false_split_pairs"]
    return all(checks.values()), checks
