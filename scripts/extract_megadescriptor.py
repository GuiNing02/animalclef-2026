"""Run revision-pinned MegaDescriptor in FP32 on the labeled AnimalCLEF cohort."""

import argparse
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from zipfile import is_zipfile

import numpy as np
import pandas as pd
from PIL import Image

from artifact_layout import artifact_dir
from global_embeddings import cuda, load_json, sha256_file, store_json


ROOT = Path(__file__).resolve().parents[1]


def feature_rows(project, raw):
    row_map = artifact_dir(project, "identity_benchmark") / "dinov2/official_only/rows.csv"
    cache = pd.read_csv(row_map, dtype={"image_id": str}, keep_default_na=False)
    metadata = pd.read_csv(raw / "metadata.csv", dtype=str, keep_default_na=False)
    fields = ["image_id", "path", "dataset", "split"]
    if (not cache[fields].equals(metadata[fields])
            or not np.array_equal(cache.image_index, np.arange(len(cache)))):
        raise ValueError("Current metadata does not match the DINOv2 image indexing")
    rows = cache.loc[cache.split.eq("train")].copy()
    if len(rows) != 13074 or not metadata.loc[rows.index, "identity"].ne("").all():
        raise ValueError("Expected the official labeled training cohort")
    for path in rows.path:
        if Path(path).is_absolute() or ".." in Path(path).parts:
            raise ValueError(f"Invalid relative image path: {path}")
    return rows.reset_index(drop=True)


def model_mega(embedding_dir, spec, torch):
    import timm
    from timm.models import swin_transformer

    folder = embedding_dir / "checkpoints" / spec["repo"].split("/")[-1]
    cfg = load_json(folder / "config.json")
    path = folder / spec["weights"]
    if (cfg["architecture"] != spec["architecture"] or cfg["num_classes"] != 0
            or cfg["num_features"] != spec["dimension"] or cfg["global_pool"] != "avg"
            or cfg["pretrained_cfg"]["input_size"] != [3, spec["size"], spec["size"]]):
        raise ValueError("Unexpected MegaDescriptor configuration")
    card = (folder / "README.md").read_text(encoding="utf-8")
    if "license: cc-by-nc-4.0" not in card:
        raise ValueError("Unexpected MegaDescriptor model card license")
    if path.stat().st_size != spec["bytes"] or sha256_file(path) != spec["sha256"] or not is_zipfile(path):
        raise ValueError("Expected the approved SHA-256 and a ZIP-format PyTorch weight file")

    timm.layers.set_fused_attn(False)
    model = timm.create_model(spec["architecture"], pretrained=False, num_classes=0, global_pool="avg", weight_init="skip")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(state, dict):
        raise ValueError("Expected an official state dictionary")
    filtered = swin_transformer.checkpoint_filter_fn(state, model)
    if not all(isinstance(value, torch.Tensor) for value in filtered.values()):
        raise ValueError("Checkpoint includes unexpected non-tensor model state")
    model.load_state_dict(filtered, strict=True)
    del state, filtered
    model.eval().to(device="cuda", dtype=torch.float32)
    metadata = {
        **spec, "url": f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{spec['weights']}",
        "source_sha256": {"model_config": sha256_file(folder / "config.json"),
                          "publisher_card": sha256_file(folder / "README.md"),
                          "timm_swin": sha256_file(Path(swin_transformer.__file__))},
        "remote_code": False, "loader": "local timm Swin; strict torch weights_only ZIP state",
        "preprocess": {"color": "RGB", "resize": [spec["size"], spec["size"]], "interpolation": "bilinear",
                       "mean": [.5, .5, .5], "std": [.5, .5, .5]},
        "precision": "fp32", "parameters": sum(p.numel() for p in model.parameters()),
        "dependencies": {name: version(name) for name in ("torch", "torchvision", "timm", "Pillow", "numpy")},
        "gpu": torch.cuda.get_device_name(), "compute_capability": list(torch.cuda.get_device_capability()),
        "cuda_runtime": torch.version.cuda,
    }
    return model, metadata


class Images:
    def __init__(self, rows, raw, size):
        from torchvision.transforms import Compose, Normalize, Resize, ToTensor

        self.files = [raw / path for path in rows.path]
        self.transform = Compose([Resize((size, size)), ToTensor(), Normalize([.5] * 3, [.5] * 3)])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with Image.open(self.files[index]) as image:
            return self.transform(image.convert("RGB"))


def check_features(output, count, spec):
    if output.shape != (count, spec["dimension"]) or not np.isfinite(output).all():
        raise ValueError(f"Unexpected MegaDescriptor features: {output.shape}")
    if not (np.linalg.norm(output, axis=1) > 0).all():
        raise ValueError("Found zero-length MegaDescriptor output")


def smoke(model, torch, images, local, spec, metadata):
    if (local / "smoke.json").exists():
        raise FileExistsError(local / "smoke.json")
    samples = torch.stack([images[i] for i in range(spec["batch"])])
    results = []
    with torch.inference_mode():
        for count in (1, spec["batch"]):
            data = samples[:count].cuda()
            model(data)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(5):
                start = perf_counter()
                embedding = model(data)
                torch.cuda.synchronize()
                times.append((perf_counter() - start) * 1000)
            peak = torch.cuda.max_memory_allocated() / 2**20
            output = embedding.cpu().numpy()
            if output.dtype != np.float32:
                raise ValueError(f"Unexpected inference precision: {output.dtype}")
            check_features(output, count, spec)
            record = {"batch": count, "shape": list(output.shape), "fp32": True, "finite": True,
                      "median_forward_ms": float(np.median(times)), "peak_allocated_mib": peak}
            results.append(record)
            print(record, flush=True)
            del data, embedding, output
    store_json(local / "smoke.json", {"model": metadata, "tests": results})


def extract(model, torch, images, rows, local, part, parts, spec, metadata, rows_hash):
    name = f"part_{part:02d}_of_{parts:02d}"
    cache = local / (name + ".npz")
    if cache.exists():
        raise FileExistsError(cache)
    loader = torch.utils.data.DataLoader(images, batch_size=spec["batch"], num_workers=2,
                                         pin_memory=True, shuffle=False)
    result = np.empty((len(rows), spec["dimension"]), dtype=np.float32)
    ptr = 0
    inference = 0.
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for batch in loader:
            before = perf_counter()
            embedding = model(batch.to("cuda", non_blocking=True)).cpu().numpy()
            inference += perf_counter() - before
            check_features(embedding, len(batch), spec)
            result[ptr:ptr+len(batch)] = embedding
            ptr += len(batch)
            if ptr == len(rows) or ptr % (spec["batch"] * 32) == 0:
                print(f"{name} {ptr}/{len(rows)}", flush=True)
    if ptr != len(rows):
        raise ValueError("Incomplete feature shard")
    with cache.with_suffix(".part").open("xb") as output:
        np.savez(output, image_index=rows.image_index.to_numpy(), embeddings=result)
    cache.with_suffix(".part").replace(cache)
    store_json(local / (name + ".json"), {"model": metadata, "rows": ptr, "parts": parts, "part": part,
               "image_rows_sha256": rows_hash, "sha256": sha256_file(cache),
               "wall_seconds": perf_counter()-start, "inference_seconds": inference,
               "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20})


def merge(rows, local, spec, parts, rows_hash):
    if (local / "manifest.json").exists():
        raise FileExistsError(local / "manifest.json")
    matrix = np.empty((len(rows), spec["dimension"]), dtype=np.float32)
    records = []
    for part in range(parts):
        name = f"part_{part:02d}_of_{parts:02d}"
        path = local / (name + ".npz")
        record = load_json(local / (name + ".json"))
        if (record["image_rows_sha256"] != rows_hash or record["sha256"] != sha256_file(path)
                or record["model"]["sha256"] != spec["sha256"]):
            raise ValueError(f"Stale feature shard: {path}")
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["image_index"], rows.image_index.to_numpy()[part::parts]):
                raise ValueError(f"Wrong row order: {path}")
            matrix[part::parts] = data["embeddings"]
        records.append(record)
    check_features(matrix, len(rows), spec)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    rows.to_csv(local / "rows.csv", index=False)
    np.save(local / "embeddings.npy", matrix, allow_pickle=False)
    np.save(local / "embeddings_l2.npy", matrix / norms, allow_pickle=False)
    manifest = {"model": records[0]["model"], "rows": len(rows), "dimension": spec["dimension"],
                "scope": "official labeled train only", "image_rows_sha256": rows_hash,
                "peak_allocated_mib": max(item["peak_allocated_mib"] for item in records),
                "sum_worker_seconds": sum(item["wall_seconds"] for item in records),
                "slowest_worker_seconds": max(item["wall_seconds"] for item in records),
                "merged_files": {name: sha256_file(local / name)
                                 for name in ("rows.csv", "embeddings.npy", "embeddings_l2.npy")},
                "shards": records}
    store_json(local / "manifest.json", manifest)
    print(f"Merged {len(rows)} × {spec['dimension']} for {spec['repo']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "extract", "merge"))
    parser.add_argument("model", choices=("T", "L"))
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("Invalid shard")
    config = load_json(ROOT / "configs/embedding_benchmark.json")
    if config["dtype"] != "fp32" or config["miewid"] != "disabled":
        parser.error("embedding benchmark only enables FP32 BVRA weights")
    spec = config["mega"][args.model]
    project, raw = args.project.resolve(), args.raw.resolve()
    rows = feature_rows(project, raw)
    rows_hash = sha256_file(raw / "metadata.csv")
    embedding_dir = artifact_dir(project, "embedding_benchmark")
    local = embedding_dir / "features" / args.model
    local.mkdir(parents=True, exist_ok=True)
    if args.stage == "merge":
        merge(rows, local, spec, args.parts, rows_hash)
        return
    torch = cuda()
    model, metadata = model_mega(embedding_dir, spec, torch)
    if args.stage == "smoke":
        smoke(model, torch, Images(rows, raw, spec["size"]), local, spec, metadata)
    else:
        saved = load_json(local / "smoke.json")
        if saved["model"]["sha256"] != spec["sha256"]:
            raise ValueError("Unverified weights for extraction")
        subset = rows.iloc[args.part::args.parts]
        extract(model, torch, Images(subset, raw, spec["size"]), subset, local,
                args.part, args.parts, spec, metadata, rows_hash)


if __name__ == "__main__":
    main()
