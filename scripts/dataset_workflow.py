"""Audit the official images and build identity-disjoint benchmark plans."""

import argparse
import itertools
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from global_embeddings import DEFAULT_CONFIG, BENCHMARK_ROOT, config, load_json, read_dataset, sha256_file, store_json


def inspect_photo(path):
    try:
        checksum = sha256_file(path)
        with Image.open(path) as image:
            width, height = image.size
            gray = np.array(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
        coefficients = cv2.dct(gray)[:8, :8].ravel()[1:]
        bits = coefficients > np.median(coefficients)
        perceptual = sum(int(bit) << i for i, bit in enumerate(bits))
        return checksum, width, height, perceptual, ""
    except (OSError, ValueError, RuntimeError) as error:
        return "", 0, 0, 0, str(error)


def audit(options, frame):
    folder = BENCHMARK_ROOT / "dataset_audit" / options["name"]
    folder.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    start = perf_counter()
    paths = frame.source_path.to_list()
    with ThreadPoolExecutor(max_workers=8) as pool:
        scan = list(pool.map(inspect_photo, paths))
    result = frame.copy()
    result[["sha256", "width", "height", "phash", "error"]] = pd.DataFrame(scan)
    result.to_csv(folder / "images.csv", index=False)
    datasets = {}
    duplicate_rows = []
    counts = []
    for name, group in result.groupby("dataset", sort=True):
        levels = {}
        for split, subset in group.groupby("split", sort=True):
            sizes = subset.loc[subset.identity.ne(""), "identity"].value_counts()
            hist = Counter(map(int, sizes))
            counts.extend((name, split, int(i), int(n)) for i, n in hist.items())
            levels[split] = {
                "images": len(subset), "labeled_images": int(subset.identity.ne("").sum()),
                "identities": len(sizes),
                "images_per_identity": {
                    "min": int(sizes.min()), "median": float(sizes.median()), "max": int(sizes.max()),
                    "histogram": dict(sorted(hist.items())),
                } if len(sizes) else None,
                "missing_identity": int(subset.identity.eq("").sum()),
                "missing_date": int(subset.date.eq("").sum()),
                "missing_species_field": int(subset.species.eq("").sum()),
                "missing_or_unknown_orientation": int(subset.orientation.isin(["", "unknown"]).sum()),
                "orientation": {str(key or "(missing)"): int(val) for key, val in subset.orientation.value_counts().items()},
                "missing_files": sum(not Path(path).is_file() for path in subset.source_path),
                "read_errors": int(subset.error.ne("").sum()),
            }
        valid = group[group.error.eq("")]
        exact = valid.groupby("sha256")
        hashes = valid.groupby("phash").image_index.agg(list).to_dict()
        buckets = [defaultdict(list) for _ in range(5)]
        # Hamming distance <=4 implies a match in at least one of five disjoint bands.
        for h in hashes:
            candidates = set()
            for band, offset in enumerate(range(0, 65, 13)):
                bucket = buckets[band][(int(h) >> offset) & 0x1fff]
                candidates.update(bucket)
                bucket.append(h)
            for other in candidates:
                distance = (int(h) ^ int(other)).bit_count()
                if distance <= 4:
                    duplicate_rows.extend((min(a,b), max(a,b), distance) for a in hashes[h] for b in hashes[other])
            duplicate_rows.extend((min(a,b), max(a,b), 0) for a,b in itertools.combinations(hashes[h], 2))
        datasets[name] = {
            "images": len(group), "splits": levels,
            "exact_duplicate_groups": int((exact.size() > 1).sum()),
            "exact_duplicate_images": int(exact.size().loc[lambda size: size > 1].sum()),
            "exact_cross_split_groups": int((exact.split.nunique() > 1).sum()),
            "exact_conflicting_labeled_groups": int((valid[valid.identity.ne("")].groupby("sha256").identity.nunique() > 1).sum()),
        }
    by_index = result.set_index("image_index")
    near = pd.DataFrame(duplicate_rows, columns=["a", "b", "phash_distance"])
    for dest, src in [("image_id", "image_id"), ("split", "split"), ("identity", "identity"), ("sha256", "sha256")]:
        for side in ("a", "b"):
            near[f"{dest}_{side}"] = near[side].map(by_index[src])
    near["exact"] = near.sha256_a.eq(near.sha256_b)
    near["dataset"] = near.a.map(by_index.dataset)
    near.sort_values(["dataset", "a", "b"]).to_csv(folder/"suspected_duplicates.csv", index=False)
    for name, values in datasets.items():
        candidates = near[near.dataset.eq(name) & ~near.exact]
        values["nonexact_phash_candidate_pairs"] = len(candidates)
        values["nonexact_cross_split_candidates"] = int(candidates.split_a.ne(candidates.split_b).sum())
    pd.DataFrame(counts, columns=["dataset", "split", "photos_per_identity", "identities"]).to_csv(
        folder/"identity_photo_histograms.csv", index=False)
    disk_paths = {str(path.relative_to(options["dataset_root"])) for path in (Path(options["dataset_root"])/"images").rglob("*") if path.is_file()}
    report = {
        "dataset_root": options["dataset_root"], "metadata_columns": list(frame.columns[:-2]),
        "metadata_sha256": sha256_file(Path(options["dataset_root"]) / options["metadata"]),
        "images": len(frame), "unlisted_image_files": sorted(disk_paths - set(frame.path)),
        "duplicate_metadata_paths": int(frame.path.duplicated().sum()),
        "near_duplicate_method": "63-bit DCT perceptual hash, per dataset, Hamming <=4; proposals only",
        "datasets": datasets, "elapsed_seconds": perf_counter()-start,
    }
    store_json(folder/"summary.json", report)
    print({name: {"images": value["images"], "duplicates": value["exact_duplicate_groups"],
                  "near_pairs": value["nonexact_phash_candidate_pairs"]} for name, value in datasets.items()}, flush=True)
    return report


def top_indices(similarity, k):
    k = min(k, similarity.shape[1])
    if not k:
        return np.empty((len(similarity), 0), dtype=np.int64)
    indices = np.argpartition(-similarity, k-1, axis=1)[:, :k]
    values = np.take_along_axis(similarity, indices, axis=1)
    return np.take_along_axis(indices, np.argsort(-values, axis=1, kind="stable"), axis=1)


def merge_dino(options, frame, shards):
    directory = BENCHMARK_ROOT/"dinov2"/options["name"]
    from numpy.lib.format import open_memmap
    model = None
    runtimes = []
    count = len(frame)
    for shard in range(shards):
        location = directory/f"shard_{shard:02d}_of_{shards:02d}"
        provenance = load_json(location/"provenance.json")
        runtime = load_json(location/"runtime.json")
        rows = frame.iloc[shard::shards]
        done = np.load(location/"completed.npy")
        if rows.image_id.tolist() != provenance["image_ids"] or not done.all():
            raise ValueError(f"Missing or misaligned DINOv2 records {location}")
        features = np.load(location/"embedding.npy", mmap_mode="r")
        if model is None:
            model = provenance["provenance"]
            merged = open_memmap(directory/"embeddings.npy", "w+", dtype=np.float32, shape=(count, features.shape[1]))
        if model != provenance["provenance"]:
            raise ValueError("DINOv2 feature shards came from different models")
        merged[shard::shards] = features
        runtimes.append(runtime)
    merged.flush()
    norms = np.linalg.norm(merged, axis=1)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Invalid DINOv2 feature norms")
    normalized = open_memmap(directory/"embeddings_l2.npy", "w+", dtype=np.float32, shape=merged.shape)
    normalized[:] = merged / norms[:, None]
    normalized.flush()
    frame[["image_index", "image_id", "path", "dataset", "split"]].to_csv(directory/"rows.csv", index=False)
    k = options["top_k"]
    for name, group in frame.groupby("dataset", sort=True):
        indices = group.image_index.to_numpy()
        unit = np.array(normalized[indices])
        similarities = open_memmap(directory/f"{name}_cosine.npy", "w+", dtype=np.float32, shape=(len(unit), len(unit)))
        scores, neighbors = [], []
        for start in range(0, len(unit), 256):
            local = unit[start:start+256] @ unit.T
            np.clip(local, -1, 1, out=local)
            end = start+len(local)
            similarities[start:end] = local
            local[np.arange(len(local)), np.arange(start,end)] = -np.inf
            top = top_indices(local, min(k, len(unit)-1))
            scores.append(np.take_along_axis(local, top, axis=1))
            neighbors.append(indices[top])
        similarities.flush()
        np.savez_compressed(directory/f"{name}_top{k}.npz", image_index=indices,
                            neighbors=np.concatenate(neighbors), cosine=np.concatenate(scores))
    report = {
        "model": model, "images": count, "embedding_dim": merged.shape[1],
        "peak_allocated_mib": max(run["peak_allocated_mib"] for run in runtimes),
        "longest_shard_seconds": max(run["wall_seconds"] for run in runtimes),
        "sum_inference_seconds": sum(run["inference_seconds"] for run in runtimes),
        "shards": runtimes, "cosine_row_index": "rows.csv, within each dataset in order",
    }
    store_json(directory/"summary.json", report)
    print(f"Merged {count} embeddings, {merged.shape[1]} dimensions", flush=True)
    return normalized


def disjoint_assignments(options, frame, seed):
    source = Path(options["existing_splits"])/f"seed_{seed}"/"assignments.csv"
    existing = pd.read_csv(source, dtype=str, keep_default_na=False)
    verified = frame.merge(existing[["image_id", "identity_id", "partition", "fit_allowed", "duplicate_group"]],
                           on="image_id", how="inner", validate="one_to_one")
    labeled = frame[frame.split.eq("train") & frame.identity.ne("")]
    assert len(verified) == len(labeled) and verified.identity.eq(verified.identity_id).all()
    assert verified.groupby(["dataset", "identity"]).partition.nunique().max() == 1
    unless_fit = verified.partition.ne("fit") | verified.fit_allowed.str.lower().eq("true")
    verified = verified[unless_fit].copy()
    return verified, source


def take_interleaved(groups, cap):
    return list(itertools.islice((x for level in itertools.zip_longest(*groups) for x in level if x is not None), cap))


def select_protocol(table, portion, rng, options):
    groups = []
    for _, group in table.groupby("identity", sort=True):
        indices = group.sort_values(["date", "image_index"]).drop_duplicates("duplicate_group").image_index.to_numpy()
        if len(indices):
            groups.append(indices)
    rng.shuffle(groups)
    cap_per_id = options["probe_images_per_identity"]
    cap = options[{"fit":"fit_query_cap_per_species","calib":"threshold_query_cap_per_species",
                   "holdout":"outer_query_cap_per_species"}[portion]]
    if portion == "fit":
        shuffled = [rng.permutation(indices)[:cap_per_id].tolist() for indices in groups]
        paired = [indices for indices in shuffled if len(indices) >= 2][: max(1, cap//4)]
        reserved = [index for indices in paired for index in indices[:2]]
        reserved_ids = set(reserved)
        other = [[index for index in indices if index not in reserved_ids] for indices in shuffled]
        nodes = reserved + take_interleaved(other, cap-len(reserved))
        return nodes, set(), set()
    eligible = [i for i, group in enumerate(groups) if len(group)>=2]
    known_groups = set(rng.choice(eligible, size=len(eligible)//2, replace=False).tolist())
    references, queries = {}, []
    for i, indices in enumerate(groups):
        if i in known_groups:
            refs = indices[:min(2, len(indices)-1)]
            references[i] = list(refs)
            queries.append(rng.permutation(indices[len(refs):])[:cap_per_id].tolist())
        else:
            queries.append(rng.permutation(indices)[:cap_per_id].tolist())
    query_indices = take_interleaved(queries, cap)
    selected_query = set(query_indices)
    gallery, known = set(), set()
    for i, refs in references.items():
        present = selected_query.intersection(queries[i])
        if present:
            gallery.update(refs)
            known.update(present)
    return sorted(selected_query | gallery), gallery, known


def positive_cross_strata(group, limit, rng):
    groups = defaultdict(list)
    for a, b in itertools.combinations(group.itertuples(), 2):
        different_view = bool(a.orientation and b.orientation and a.orientation != b.orientation)
        different_day = bool(a.date and b.date and a.date != b.date)
        groups[(different_view, different_day)].append((min(a.image_index,b.image_index), max(a.image_index,b.image_index)))
    for pairs in groups.values():
        rng.shuffle(pairs)
    return take_interleaved([groups[key] for key in sorted(groups, reverse=True)], limit)


def make_pair_plan(selected, normalized, gallery, rng, options, dataset):
    indices = selected.image_index.to_numpy()
    identities = selected.identity.to_numpy()
    orientations = selected.orientation.to_numpy()
    similarity = normalized[indices] @ normalized[indices].T
    np.fill_diagonal(similarity, -np.inf)
    index_lookup = {image_index: index for index, image_index in enumerate(indices)}
    plan = {}

    def mark(a, b, kind):
        pair = (min(int(a), int(b)), max(int(a), int(b)))
        record = plan.setdefault(pair, set())
        record.add(kind)

    pos_count = 0
    for _, group in selected.groupby("identity_id"):
        for a, b in positive_cross_strata(group, options["positive_cap_per_identity"], rng):
            mark(a, b, "positive")
            pos_count += 1
    same = identities[:,None] == identities[None,:]
    hard_scores = np.where(same, -np.inf, similarity)
    # Prefer same or unrecorded pose for hard negatives if scores are similar.
    view_compatible = (orientations[:,None] == orientations[None,:]) | (orientations[:,None] == "")
    hard_scores = hard_scores + np.where(view_compatible, 0.025, 0)
    hard_top = top_indices(hard_scores, min(3, max(1, len(indices)-1)))
    candidates = [(a,b) for a in rng.permutation(len(indices)) for b in hard_top[a] if not same[a,b]]
    hard = set()
    for a, b in candidates:
        pair = tuple(sorted((a,b)))
        if len(hard) >= pos_count:
            break
        if pair not in hard:
            hard.add(pair)
            mark(indices[a], indices[b], "hard_negative")
    random = set()
    if len(np.unique(identities)) > 1:
        for _ in range(max(100, pos_count*25)):
            if len(random) >= pos_count:
                break
            a, b = sorted(rng.integers(len(indices), size=2))
            if not same[a,b] and (a,b) not in hard and (a,b) not in random:
                random.add((a,b))
                mark(indices[a], indices[b], "random_negative")

    for a, neighbor_indices in enumerate(top_indices(similarity, min(options["local_candidates_per_image"], max(0, len(indices)-1)))):
        for b in neighbor_indices:
            mark(indices[a], indices[b], "graph")
    if dataset == "SalamanderID2025":
        crosses = (orientations[:,None] != orientations[None,:]) & (orientations[:,None] != "") & (orientations[None,:] != "")
        cross_scores = np.where(crosses, similarity, -np.inf)
        for a, neighbor_indices in enumerate(top_indices(cross_scores, min(2, len(indices)))):
            for b in neighbor_indices:
                if np.isfinite(cross_scores[a, b]):
                    mark(indices[a], indices[b], "graph_cross_view")

    rerank = []
    if len(gallery):
        gallery_positions = [i for i,index in enumerate(indices) if index in gallery]
        query_positions = [i for i,index in enumerate(indices) if index not in gallery]
        compare = similarity[np.ix_(query_positions, gallery_positions)]
        top = top_indices(compare, options["top_k"])
        selected_for_local = set(rng.choice(len(query_positions), size=min(18,len(query_positions)), replace=False).tolist())
        for row, query in enumerate(query_positions):
            for place, col in enumerate(top[row], start=1):
                ref = gallery_positions[col]
                rerank.append((int(indices[query]),int(indices[ref]),place,float(similarity[query,ref]),row in selected_for_local))
                if row in selected_for_local and dataset in {"LynxID2025", "SeaTurtleID2022"}:
                    mark(indices[query], indices[ref], "rerank")
                if place <= options["local_candidates_per_image"]:
                    mark(indices[query], indices[ref], "graph_gallery")

    rows = []
    for (a, b), flags in sorted(plan.items()):
        x, y = index_lookup[a], index_lookup[b]
        rows.append({
            "a": a, "b": b, "same_id": bool(same[x,y]), "cosine": float(similarity[x,y]),
            "pair_sample": next((name for name in ("positive","hard_negative","random_negative") if name in flags), ""),
            "graph_candidate": any(name.startswith("graph") for name in flags),
            "rerank_candidate": "rerank" in flags,
            "orientation_a": orientations[x], "orientation_b": orientations[y],
        })
    return pd.DataFrame(rows), pd.DataFrame(rerank, columns=["query","gallery","rank","cosine","locally_sampled"])


def make_plans(options, frame, normalized):
    target = BENCHMARK_ROOT/"splits"/options["name"]
    summary = {}
    union = defaultdict(set)
    variants = defaultdict(set)
    for seed in options["seeds"]:
        subset, source = disjoint_assignments(options, frame, seed)
        for dataset, part in subset.groupby("dataset", sort=True):
            for portion, rows in part.groupby("partition", sort=True):
                rng = np.random.default_rng(seed + sum(map(ord, dataset+portion)))
                nodes, gallery, known = select_protocol(rows, portion, rng, options)
                selected = rows.set_index("image_index", drop=False).loc[sorted(nodes)].copy()
                selected["role"] = ["gallery" if i in gallery else "fit" if portion=="fit" else "query" for i in selected.image_index]
                selected["known"] = selected.image_index.isin(known)
                pair, rerank = make_pair_plan(selected, normalized, gallery, rng, options, dataset)
                folder = target/f"seed_{seed}"/dataset/portion
                folder.mkdir(parents=True, exist_ok=True)
                selected.to_csv(folder/"images.csv", index=False)
                pair.to_csv(folder/"pairs.csv", index=False)
                rerank.to_csv(folder/"retrieval_top50.csv", index=False)
                if seed in options["local_evaluation_seeds"]:
                    union[dataset].update(zip(pair.a, pair.b))
                    regional = pair[pair.pair_sample.ne("") | pair.graph_candidate | pair.rerank_candidate]
                    variants[dataset].update(zip(regional.a, regional.b))
                record = {
                    "source": str(source), "source_sha256": sha256_file(source),
                    "identities": int(selected.identity.nunique()), "images": len(selected),
                    "gallery": len(gallery), "known_queries": len(known),
                    "unknown_queries": int((selected.role.eq("query") & ~selected.known).sum()),
                    "pair_samples": {key:int(v) for key,v in pair[pair.pair_sample.ne("")].pair_sample.value_counts().items()},
                    "graph_candidates": int(pair.graph_candidate.sum()),
                    "local_rerank_candidates": int(pair.rerank_candidate.sum()),
                }
                store_json(folder/"summary.json", record)
                summary[f"{seed}/{dataset}/{portion}"] = record
    for dataset, pairs in union.items():
        pd.DataFrame(sorted(pairs), columns=["a","b"]).to_csv(target/f"{dataset}_local_pairs.csv", index=False)
        pd.DataFrame(sorted(variants[dataset]), columns=["a","b"]).to_csv(target/f"{dataset}_regional_pairs.csv", index=False)
    store_json(target/"summary.json", {
        "groups": summary,
        "positive_sampling": "round robin over same/cross date and same/cross orientation strata per identity",
        "fit_sampling": "reserve two photos each for a subset of multi-image identities before distributing remaining capacity across identities",
        "hard_negative": "top DINO cosine among different identities, small same-view bonus",
        "random_negative": "uniform different-identity draws, excluding sampled hard negatives",
        "partition_policy": "legacy disjoint identity partitions and fit_allowed, rebuilt galleries from within current threshold/outer partition",
        "cross_view_graph": "salamander adds two best cross-view neighbors per photo without using identities",
        "local_pairs": {name: len(pairs) for name,pairs in union.items()},
        "region_pairs": {name: len(pairs) for name,pairs in variants.items()},
        "shared_outer_identities": "legacy global holdout reused across seeds; scores are repeated validations, not independent folds",
        "local_evaluation_seeds": options["local_evaluation_seeds"],
    })
    print({name: len(pairs) for name,pairs in union.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit","plan","merge"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--shards", type=int, default=4)
    args = parser.parse_args()
    options = config(args.config)
    frame = read_dataset(options)
    if args.stage == "audit":
        audit(options, frame)
    elif args.stage == "merge":
        merge_dino(options, frame, args.shards)
    else:
        unit = np.load(BENCHMARK_ROOT/"dinov2"/options["name"]/"embeddings_l2.npy", mmap_mode="r")
        make_plans(options, frame, unit)


if __name__ == "__main__":
    main()
