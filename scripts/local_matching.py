"""Cache local descriptors once, then run LightGlue and CPU geometry."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import h5py
import numpy as np
import pandas as pd

from artifact_layout import artifact_dir, cache_field
from global_embeddings import (
    DEFAULT_CONFIG, BENCHMARK_ROOT, ROOT, config, cuda, load_json, read_dataset, sha256_file, store_json,
)


METHODS = {"aliked": 128, "disk": 128, "superpoint-open": 256}
RAW_FALLBACKS = {"spot localization unavailable", "spot crop rejected"}
STAT_COLUMNS = [
    "points_a", "points_b", "matches", "mean_confidence", "median_confidence", "match_ratio",
    "raw_coverage_a", "raw_coverage_b",
    "affine_inliers", "affine_inlier_ratio", "affine_error", "affine_coverage_a", "affine_coverage_b",
    "homography_inliers", "homography_inlier_ratio", "homography_error",
    "homography_coverage_a", "homography_coverage_b",
]


def image_variant(path, variant):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    if variant == "raw":
        return rgb, [0, 0, width, height, 0, "original"]

    if variant.startswith("salamander"):
        yellow = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (14, 90, 112), (43, 255, 255))
        count, components, shape, centers = cv2.connectedComponentsWithStats(yellow)
        keep = [i for i in range(1, count) if max(4, height * width * 0.00002) <= shape[i, 4] <= height * width * 0.08]
        if len(keep) < 3:
            return rgb, [0, 0, width, height, 0, "spot localization unavailable"]
        points = centers[keep]
        x1, y1 = np.maximum(0, np.quantile(points, 0.05, axis=0) - [0.12 * width, 0.08 * height]).astype(int)
        x2, y2 = np.minimum([width, height], np.quantile(points, 0.95, axis=0) + [0.12 * width, 0.08 * height]).astype(int)
        if x2-x1 < width * 0.22 or y2-y1 < height * 0.23:
            return rgb, [0, 0, width, height, 0, "spot crop rejected"]
        cropped = rgb[y1:y2, x1:x2].copy()
        angle = 0.0
        if variant == "salamander_aligned":
            _, _, axes = np.linalg.svd(points-points.mean(axis=0), full_matrices=False)
            angle = float(np.degrees(np.arctan2(axes[0, 1], axes[0, 0])) % 180 - 90)
            h, w = cropped.shape[:2]
            rotate = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            turn_cos, turn_sin = abs(rotate[0, 0]), abs(rotate[0, 1])
            out_w = int(np.ceil(w*turn_cos + h*turn_sin))
            out_h = int(np.ceil(w*turn_sin + h*turn_cos))
            rotate[:, 2] += [out_w/2 - w/2, out_h/2 - h/2]
            cropped = cv2.warpAffine(cropped, rotate, (out_w, out_h), borderMode=cv2.BORDER_REFLECT_101)
        if variant == "salamander_spots":
            mask = np.isin(components[y1:y2, x1:x2], keep).astype(np.uint8)
            margin = max(3, int(min(cropped.shape[:2]) * 0.055) | 1)
            mask = cv2.dilate(mask, np.ones((margin, margin), dtype=np.uint8))
            gray = cv2.cvtColor(cropped, cv2.COLOR_RGB2GRAY)
            cropped[mask == 0] = (gray[mask == 0, None] * 0.35).astype(np.uint8)
        return cropped, [int(x1), int(y1), int(x2), int(y2), angle, "yellow-region heuristic"]

    if variant == "turtle_head":
        # Published AnimalCLEF files already show the head. Compare a loose head-center crop.
        x1, y1, x2, y2 = round(width*.09), round(height*.08), round(width*.91), round(height*.92)
        return rgb[y1:y2, x1:x2].copy(), [x1, y1, x2, y2, 0, "center head candidate"]

    if variant == "lizard_ventral":
        # Bright, relatively unsaturated ventral skin is a proposal, with loose margins.
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        light = cv2.inRange(hsv, (0, 0, 92), (179, 110, 255))
        light[:height//6] = light[height*5//6:] = 0
        light[:, :width//6] = light[:, width*5//6:] = 0
        yy, xx = np.nonzero(light)
        if len(xx) > 0.012 * width * height:
            x_center, y_center = np.clip(np.median([xx/width, yy/height], axis=1), .40, .60)
        else:
            x_center, y_center = .5, .52
        x1 = max(0, round((x_center-.37)*width))
        x2 = min(width, round((x_center+.37)*width))
        y1 = max(0, round((y_center-.34)*height))
        y2 = min(height, round((y_center+.34)*height))
        return rgb[y1:y2, x1:x2].copy(), [x1, y1, x2, y2, 0, "loose ventral proposal"]
    raise ValueError(f"Unknown crop variant: {variant}")


def initialize_weights(method, checkpoint_root=None):
    from check_lightglue import weight_cache
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    return weight_cache(method) if checkpoint_root is None else weight_cache(method, checkpoint_root)


def local_root(options):
    return BENCHMARK_ROOT / "local_features" / options["name"]


def reuse_smoke_test_descriptors(method, frame, variant, edge):
    if variant != "raw" or edge != 640:
        return {}
    smoke_test_dir = artifact_dir(ROOT, "gpu_validation")
    input_manifest = smoke_test_dir / "benchmarks" / "inputs.json"
    run_summary = smoke_test_dir / "benchmarks" / "summary.json"
    caches = [smoke_test_dir / "lightglue" / f"{method}_fp32_{cap}.npz" for cap in (512, 1024)]
    if not all(path.is_file() for path in (input_manifest, run_summary, *caches)):
        return {}
    manifest = load_json(input_manifest)
    summary = load_json(run_summary)
    run = next((row for row in summary["runs"]
                if row["model"] == method and row["precision"] == "fp32" and row["exit_code"] == 0), None)
    if run is None:
        return {}
    _, weights = initialize_weights(method)
    if run["metrics"]["weights"] != weights or run["metrics"]["resize_long_edge"] != edge:
        return {}
    ids = {row.image_id: row for row in frame.itertuples()}
    results = {}
    for index, image_id in enumerate(manifest["local_pair_ids"]):
        row = ids.get(image_id)
        if row is None:
            continue
        photo = next(row for row in manifest["images"] if row["image_id"] == image_id)
        if sha256_file(row.source_path) == photo["sha256"]:
            results[row.image_index] = (index, photo["size_wh"])
    return results


def open_feature_cache(path, count, dimension, settings):
    path.parent.mkdir(parents=True, exist_ok=True)
    file = h5py.File(path, "a")
    signature = json.dumps(settings, sort_keys=True)
    if "signature" in file.attrs and file.attrs["signature"] != signature:
        file.close()
        raise ValueError(f"Feature cache settings changed: {path}")
    file.attrs["signature"] = signature
    if "done" not in file:
        file.create_dataset("done", (count,), dtype="bool")
        file.create_dataset("smoke_test_cache", (count,), dtype="bool")
        file.create_dataset("counts", (count,), dtype="i4")
        file.create_dataset("sizes", (count, 2), dtype="i4")
        file.create_dataset("coords", (count, 1024, 2), dtype="f4", chunks=(1, 1024, 2))
        file.create_dataset("scores", (count, 1024), dtype="f4", chunks=(1, 1024))
        file.create_dataset("descriptors", (count, 1024, dimension), dtype="f4", chunks=(1, 1024, dimension))
        file.create_dataset("crops", (count, 5), dtype="f4")
        file.create_dataset("crop_method", (count,), dtype=h5py.string_dtype())
    if "raw_reused" not in file:
        file.create_dataset("raw_reused", (count,), dtype="bool")
    return file


def extract_needed(options, frame, image_indices, method, dataset, variant, *,
                   output_path=None, checkpoint_root=None, use_smoke_test_cache=True):
    torch = cuda()
    from lightglue import ALIKED, DISK
    from check_lightglue import open_superpoint

    revision, weights = initialize_weights(method, checkpoint_root)
    edge = options["local_max_edge"]
    path = output_path if output_path is not None else local_root(options)/dataset/variant/f"{method}.h5"
    specification = {
        "method": method, "code": revision, "weights": weights, "variant": variant, "transform_version": 1,
        "input_edge": edge, "max_points": 1024, "fp32": True,
        "metadata_sha256": sha256_file(Path(options["dataset_root"]) / options["metadata"]),
    }
    legacy = reuse_smoke_test_descriptors(method, frame, variant, edge) if use_smoke_test_cache else {}
    options_by_method = {
        "aliked": lambda: ALIKED(max_num_keypoints=1024, detection_threshold=0.0),
        "disk": lambda: DISK(max_num_keypoints=1024),
        "superpoint-open": lambda: open_superpoint(1024, weights[0]),
    }

    elapsed = perf_counter()
    cv2.setNumThreads(1)
    manifest_path = path.with_suffix(".json")
    with ExitStack() as stack:
        cache = stack.enter_context(open_feature_cache(path, len(frame), METHODS[method], specification))
        raw_path = path.parent.parent/"raw"/path.name
        source_cache = stack.enter_context(h5py.File(raw_path,"r")) if variant != "raw" and raw_path.is_file() else None
        done = cache["done"][:]
        missing = [int(i) for i in sorted(set(image_indices)) if not done[i]]
        reused = int(sum(i in legacy for i in missing))
        print(f"{dataset}/{variant}/{method}: {len(missing)} uncached images, {reused} reusable GPU validation results", flush=True)
        model = options_by_method[method]().eval().cuda() if len(missing) > reused else None
        torch.cuda.reset_peak_memory_stats()
        for position, index in enumerate(missing):
            exact_raw_reuse = False
            smoke_test_reuse = index in legacy
            if index in legacy:
                source_index, size = legacy[index]
                npz = artifact_dir(ROOT, "gpu_validation")/"lightglue"/f"{method}_fp32_1024.npz"
                with np.load(npz, allow_pickle=False) as old:
                    points, scores, descriptors = (
                        old[f"{name}_{source_index}"] for name in ("keypoints", "keypoint_scores", "descriptors")
                    )
                crop = [0, 0, *size, 0, "GPU validation original"]
            else:
                row = frame.iloc[index]
                image, crop = image_variant(row.source_path, variant)
                size = image.shape[1::-1]
                if source_cache is not None and crop[5] in RAW_FALLBACKS and source_cache["done"][index]:
                    n = source_cache["counts"][index]
                    points, scores, descriptors = (source_cache[key][index, :n] for key in ("coords","scores","descriptors"))
                    smoke_test_reuse = bool(source_cache[cache_field(source_cache, "smoke_test_cache")][index])
                    exact_raw_reuse = True
                else:
                    with torch.inference_mode():
                        tensor = torch.from_numpy(image).permute(2, 0, 1).cuda().float().div_(255)
                        result = model.extract(tensor, resize=edge)
                        points, scores, descriptors = (
                            result[key][0].cpu().numpy() for key in ("keypoints", "keypoint_scores", "descriptors")
                        )
                        del result, tensor
            order = np.argsort(-scores, kind="stable")
            n = len(points)
            if n > 1024 or not all(np.isfinite(v).all() for v in (points, scores, descriptors)):
                raise ValueError(f"Bad features for image index {index}")
            cache["coords"][index, :n] = points[order]
            cache["scores"][index, :n] = scores[order]
            cache["descriptors"][index, :n] = descriptors[order]
            cache["counts"][index] = n
            cache["sizes"][index] = size
            cache["crops"][index] = crop[:5]
            cache["crop_method"][index] = crop[5]
            cache[cache_field(cache, "smoke_test_cache")][index] = smoke_test_reuse
            cache["raw_reused"][index] = exact_raw_reuse
            cache["done"][index] = True
            if (position+1) % 100 == 0:
                cache.flush()
                print(f"Cached {position+1}/{len(missing)} {dataset}/{variant}/{method}", flush=True)
        cache.flush()
        runtime = perf_counter() - elapsed
        peak = torch.cuda.max_memory_allocated() / 1024**2
        previous = load_json(manifest_path) if manifest_path.exists() else {}
        store_json(manifest_path, {
            **specification, "cached_count": int(cache["done"][:].sum()),
            "smoke_test_reused": int(cache[cache_field(cache, "smoke_test_cache")][:].sum()),
            "identical_raw_fallbacks_reused": int(cache["raw_reused"][:].sum()),
            "incremental_seconds": previous.get("incremental_seconds", 0.0) + (runtime if missing else 0),
            "peak_allocated_mib": max(peak, previous.get("peak_allocated_mib", 0.0)),
        })
    return path


def coverage(points, size):
    if len(points) < 3:
        return 0.0
    hull = cv2.convexHull(np.ascontiguousarray(points, dtype=np.float32))
    return min(1.0, cv2.contourArea(hull) / np.prod(size))


def filter_geometry(a, b, size_a, size_b, mode):
    minimum = 3 if mode == "affine" else 4
    if len(a) < minimum:
        return [0, 0.0, np.nan, 0.0, 0.0]
    if mode == "affine":
        transform, mask = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if transform is not None:
            transform = np.vstack([transform, [0, 0, 1]])
    else:
        transform, mask = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    if transform is None or mask is None or not np.isfinite(transform).all():
        return [0, 0.0, np.nan, 0.0, 0.0]
    good = mask.ravel().astype(bool)
    n = int(good.sum())
    if not n:
        return [0, 0.0, np.nan, 0.0, 0.0]
    projected = cv2.perspectiveTransform(a[good, None], transform)[:, 0]
    errors = np.linalg.norm(projected - b[good], axis=1)
    return [n, n / len(a), float(np.median(errors)), coverage(a[good], size_a), coverage(b[good], size_b)]


def pair_statistics(count_a, count_b, points_a, points_b, size_a, size_b, scores):
    # Use a common 640-pixel geometric coordinate scale for all source sizes.
    norm_a, norm_b = 640.0 / max(size_a), 640.0 / max(size_b)
    a = np.ascontiguousarray(points_a * norm_a, dtype=np.float32)
    b = np.ascontiguousarray(points_b * norm_b, dtype=np.float32)
    sa, sb = size_a * norm_a, size_b * norm_b
    return [
        count_a, count_b, len(scores), float(scores.mean()) if len(scores) else 0.0,
        float(np.median(scores)) if len(scores) else 0.0, len(scores) / max(1, min(count_a, count_b)),
        coverage(a, sa), coverage(b, sb),
        *filter_geometry(a, b, sa, sb, "affine"),
        *filter_geometry(a, b, sa, sb, "homography"),
    ]


def texas_pairs(frame):
    import itertools
    indices = frame.loc[frame.dataset.eq("TexasHornedLizards"), "image_index"].tolist()
    return pd.DataFrame(itertools.combinations(indices, 2), columns=["a", "b"])


def match_pairs(options, frame, pairs, method, dataset, variant, part, parts, caps, output_scope=None,
                *, descriptor_cache=None, output_directory=None, checkpoint_root=None, overlay_cache=None):
    torch = cuda()
    from lightglue import LightGlue

    cv2.setNumThreads(1)
    revision, weights = initialize_weights(method, checkpoint_root)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    directory = (output_directory if output_directory is not None else
                 BENCHMARK_ROOT/"pair_benchmark"/options["name"]/dataset/(output_scope or variant)/method)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory/f"part_{part:02d}_of_{parts:02d}_kp{'-'.join(map(str,caps))}.csv.gz"
    cache_path = (descriptor_cache if descriptor_cache is not None else
                  local_root(options)/dataset/variant/f"{method}.h5")
    selected = pairs.iloc[part::parts][["a", "b"]].to_numpy(dtype=np.int32)
    plan_hash = hashlib.sha256(selected.tobytes()).hexdigest()
    meta = target.with_suffix(".json")
    old = load_json(meta) if meta.exists() else {}
    if old and (old["plan_sha256"] != plan_hash or old["keypoint_caps"] != caps):
        raise ValueError(f"Pair plan changed for {target}")
    if target.exists() and old.get("completed") == len(selected)*len(caps):
        return target

    matcher = LightGlue(features="superpoint" if method == "superpoint-open" else method,
                        flash=False, mp=False).eval().cuda()
    chunks = directory/(target.name + ".chunks")
    chunks.mkdir(exist_ok=True)
    job = chunks / "plan.json"
    descriptor = {"plan_sha256": plan_hash, "caps": caps, "count": len(selected)}
    if job.exists() and load_json(job) != descriptor:
        raise ValueError(f"Cannot resume different pairs from {chunks}")
    store_json(job, descriptor)
    started = perf_counter()
    print(f"{dataset}/{variant}/{method} part {part}/{parts}: {len(selected)} pairs x {caps}", flush=True)
    with ExitStack() as stack:
        cache = stack.enter_context(h5py.File(cache_path, "r"))
        overlay = stack.enter_context(h5py.File(overlay_cache, "r")) if overlay_cache is not None else None
        workers = stack.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=2))
        needed = np.unique(selected)
        done = cache["done"][:]
        available = done if overlay is None else done | overlay["done"][:]
        if not available[needed].all():
            raise ValueError(f"Some image features are missing: {cache_path}")
        smoke_test_flags = cache[cache_field(cache, "smoke_test_cache")][:]
        original = {}
        if smoke_test_flags[needed].any() and 512 in caps:
            manifest = load_json(artifact_dir(ROOT, "gpu_validation")/"benchmarks"/"inputs.json")
            sources = dict(zip(frame.image_id.astype(str), frame.image_index))
            with np.load(artifact_dir(ROOT, "gpu_validation")/"lightglue"/f"{method}_fp32_512.npz", allow_pickle=False) as arrays:
                for index, image_id in enumerate(manifest["local_pair_ids"]):
                    row = sources[str(image_id)]
                    if smoke_test_flags[row]:
                        original[row] = tuple(arrays[f"{key}_{index}"] for key in ["keypoints", "descriptors"])

        @lru_cache(maxsize=384)
        def read_image(index):
            descriptor = cache if done[index] else overlay
            n = int(descriptor["counts"][index])
            return descriptor["coords"][index, :n], descriptor["descriptors"][index, :n], descriptor["sizes"][index]

        @lru_cache(maxsize=64)
        def on_device(index, cap):
            points, descriptors, size = read_image(index)
            if cap == 512 and index in original:
                points, descriptors = original[index]
            coords = points[:cap]
            data = {
                "keypoints": torch.as_tensor(coords, device="cuda")[None],
                "descriptors": torch.as_tensor(descriptors[:cap], device="cuda")[None],
                "image_size": torch.as_tensor(size, device="cuda", dtype=torch.float32)[None],
            }
            return data, coords, size

        row_count = 0
        columns = ["a", "b", "cap", *STAT_COLUMNS]
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for start in range(0, len(selected), 256):
                chunk = chunks/f"{start:07d}.csv.gz"
                if chunk.is_file():
                    row_count += len(pd.read_csv(chunk))
                    continue
                pending = []
                for a, b in selected[start:start+256]:
                    for cap in caps:
                        data_a, coords_a, size_a = on_device(int(a), cap)
                        data_b, coords_b, size_b = on_device(int(b), cap)
                        result = matcher({"image0": data_a, "image1": data_b})
                        indices = result["matches"][0].cpu().numpy()
                        scores = result["scores"][0].cpu().numpy()
                        if not np.isfinite(scores).all():
                            raise ValueError(f"Non-finite LightGlue confidence: {a}, {b}, {cap}")
                        geometry = workers.submit(
                            pair_statistics, len(coords_a), len(coords_b), coords_a[indices[:,0]],
                            coords_b[indices[:,1]], size_a, size_b, scores,
                        )
                        pending.append((int(a), int(b), cap, geometry))
                rows = [[a, b, cap, *future.result()] for a, b, cap, future in pending]
                tmp = chunk.with_name(chunk.name + ".part")
                pd.DataFrame(rows, columns=columns).to_csv(tmp, index=False, compression="gzip")
                tmp.replace(chunk)
                row_count += len(rows)
                if (start // 256) % 4 == 0:
                    print(f"{dataset}/{variant}/{method} part {part}: {row_count}/{len(selected)*len(caps)}",
                          flush=True)
        paths = sorted(chunks.glob("*.csv.gz"))
        output = pd.concat((pd.read_csv(file) for file in paths), ignore_index=True) if paths else pd.DataFrame(columns=columns)
        expected = len(selected)*len(caps)
        if len(output) != expected or output.duplicated(["a", "b", "cap"]).any():
            raise ValueError(f"Incomplete or stale chunks at {chunks}")
        temporary = target.with_name(target.name + ".part")
        output.to_csv(temporary, index=False, compression="gzip")
        temporary.replace(target)
        store_json(meta, {
            "dataset": dataset, "variant": variant, "method": method, "lightglue_commit": revision,
            "weights": weights, "keypoint_caps": caps, "plan_sha256": plan_hash, "completed": expected,
            "wall_seconds": perf_counter()-started, "geometry_threshold_px_at_640": 3.0,
            "peak_allocated_mib": torch.cuda.max_memory_allocated()/1024**2,
            "flash": False, "mp": False, "precision": "fp32",
        })
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["cache", "match"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset", default="TexasHornedLizards")
    parser.add_argument("--method", choices=METHODS, default="aliked")
    parser.add_argument("--variant", default="raw")
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--caps", type=int, nargs="+", default=[512, 1024])
    parser.add_argument("--output-scope", choices=["rerank"])
    args = parser.parse_args()
    if not 0 <= args.part < args.parts or not set(args.caps) <= {512, 1024}:
        parser.error("invalid part or keypoint cap")
    options = config(args.config)
    frame = read_dataset(options)
    if args.pairs:
        pairs = pd.read_csv(args.pairs).loc[:, ["a", "b"]].drop_duplicates().sort_values(["a", "b"])
    elif args.dataset == "TexasHornedLizards":
        pairs = texas_pairs(frame)
    else:
        parser.error("--pairs is required for other species")
    if args.stage == "cache":
        extract_needed(options, frame, pairs.to_numpy().ravel(), args.method, args.dataset, args.variant)
    else:
        match_pairs(options, frame, pairs, args.method, args.dataset, args.variant,
                    args.part, args.parts, args.caps, args.output_scope)


if __name__ == "__main__":
    main()
