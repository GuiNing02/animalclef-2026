"""Extract and cache global image embeddings."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter

from artifact_layout import artifact_dir, normalize_record
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = artifact_dir(ROOT, "identity_benchmark")
DEFAULT_CONFIG = ROOT / "configs" / "benchmark_official.json"


def load_json(path):
    return normalize_record(json.loads(Path(path).read_text(encoding="utf-8")))


def store_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256_file(path):
    with open(path, "rb") as file:
        checksum = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def config(path):
    path = Path(path)
    options = load_json(path)
    if "extends" in options:
        options = {**load_json(path.parent / options["extends"]), **options}
    if options["miewid"] != "disabled":
        raise ValueError("MiewID is disabled for identity benchmark")
    return options


def read_dataset(options):
    root = Path(options["dataset_root"]).resolve()
    metadata = pd.read_csv(root / options["metadata"], dtype=str, keep_default_na=False)
    columns = {"image_id", "identity", "path", "date", "orientation", "species", "split", "dataset"}
    if not columns <= set(metadata.columns) or metadata.image_id.duplicated().any():
        raise ValueError("Unexpected official metadata schema or duplicate image IDs")
    metadata["source_path"] = [
        str(path) if (path := (root / name).resolve()).is_relative_to(root) else ""
        for name in metadata.path
    ]
    metadata["image_index"] = np.arange(len(metadata))
    return metadata


def cuda():
    import torch

    if torch.__version__ != "2.5.1+cu121" or torch.version.cuda != "12.1":
        raise RuntimeError(f"Unexpected PyTorch/CUDA versions {torch.__version__}, {torch.version.cuda}")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (6, 1):
        raise RuntimeError("Select a TITAN X Pascal GPU using CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(2)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    return torch


def dino_model(model_options):
    os.environ["XFORMERS_DISABLED"] = "1"
    torch = cuda()
    from torchvision.transforms import Compose, InterpolationMode, Normalize, Resize, ToTensor

    code = ROOT / "third_party" / "dinov2"
    revision = subprocess.check_output(["git", "-C", str(code), "rev-parse", "HEAD"], text=True).strip()
    if revision != model_options["revision"]:
        raise ValueError(f"DINOv2 checkout mismatch: {revision}")
    weight = ROOT / "checkpoints" / "dinov2" / model_options["weights"].rsplit("/", 1)[-1]
    checksum = sha256_file(weight)
    if checksum != model_options["checkpoint_sha256"]:
        raise ValueError(f"DINOv2 checkpoint checksum mismatch: {weight}")
    provenance = {
        **model_options, "source": "https://github.com/facebookresearch/dinov2",
        "checkpoint_sha256": checksum, "checkpoint": str(weight), "precision": "fp32",
        "transform": "RGB, bicubic square resize, ImageNet normalization",
    }
    model = torch.hub.load(str(code), model_options["model"], source="local", pretrained=False)
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
    size = model_options["resolution"]
    prepare = Compose([
        Resize((size, size), interpolation=InterpolationMode.BICUBIC),
        ToTensor(),
        Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    return model.eval().to("cuda"), prepare, provenance


def extract_dino(options, batch_size, shard, shards, smoke):
    torch = cuda()
    frame = read_dataset(options)
    rows = frame.iloc[shard::shards]
    root = BENCHMARK_ROOT / "dinov2" / options["name"]
    target = root / f"shard_{shard:02d}_of_{shards:02d}"
    if smoke:
        target = root / "single_image"
        rows = rows.iloc[:1]
    target.mkdir(parents=True, exist_ok=True)
    model, prepare, provenance = dino_model(options["dinov2"])
    identity = {
        "provenance": provenance, "image_ids": rows.image_id.tolist(),
        "metadata_sha256": sha256_file(Path(options["dataset_root"]) / options["metadata"]),
    }
    path = target / "provenance.json"
    if path.exists() and load_json(path) != identity:
        raise ValueError(f"Cache belongs to a different model or dataset: {target}")

    from numpy.lib.format import open_memmap
    count = len(rows)
    matrix_path = target / "embedding.npy"
    flags_path = target / "completed.npy"
    if path.exists():
        matrix = open_memmap(matrix_path, "r+")
        done = open_memmap(flags_path, "r+")
    else:
        matrix = open_memmap(matrix_path, "w+", dtype=np.float32, shape=(count, model.embed_dim))
        done = open_memmap(flags_path, "w+", dtype=np.bool_, shape=(count,))
        done[:] = False
        done.flush()
        store_json(path, identity)
    missing = np.flatnonzero(~done)
    sources = rows.source_path.to_numpy()
    paths = rows.path.tolist()
    print(f"DINOv2 {shard}/{shards}: {len(missing)} pending, batch={batch_size}, GPU={torch.cuda.get_device_name()}", flush=True)
    from torch.utils.data import DataLoader, Dataset

    class ImageBatches(Dataset):
        def __len__(self):
            return len(missing)

        def __getitem__(self, item):
            index = missing[item]
            with Image.open(sources[index]) as image:
                return index, prepare(image.convert("RGB"))

    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    inference_seconds = 0.0
    if len(missing):
        loader = DataLoader(ImageBatches(), batch_size=batch_size, num_workers=0 if smoke else 2,
                            pin_memory=not smoke)
        with torch.inference_mode():
            for step, (positions, batch) in enumerate(loader):
                tick = perf_counter()
                result = model(batch.to("cuda", non_blocking=True)).cpu().numpy()
                inference_seconds += perf_counter() - tick
                indices = positions.numpy()
                if result.shape != (len(indices), model.embed_dim) or not np.isfinite(result).all():
                    raise ValueError(f"Non-finite or invalid DINOv2 result for {paths[indices[0]]}")
                matrix[indices] = result
                done[indices] = True
                if step % 50 == 0:
                    matrix.flush()
                    done.flush()
                if step % 200 == 0:
                    print(f"DINOv2 shard {shard}: {int(done.sum())}/{count}, {perf_counter()-start:.1f}s", flush=True)
    matrix.flush()
    done.flush()
    runtime = {
        "rows": count, "completed": int(done.sum()), "new_rows": len(missing),
        "embedding_dim": model.embed_dim, "batch_size": batch_size,
        "wall_seconds": perf_counter() - start, "inference_seconds": inference_seconds,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "device": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
    }
    store_json(target / "runtime.json", runtime)
    print(runtime, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or not 0 <= args.shard < args.shards:
        parser.error("positive batch size and 0 <= shard < shards required")
    extract_dino(config(args.config), args.batch_size, args.shard, args.shards, args.smoke)


if __name__ == "__main__":
    main()
