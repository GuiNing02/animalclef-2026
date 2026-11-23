"""Extract and match local features from one pair of real images on CUDA."""

import argparse
import importlib.util
import os
from pathlib import Path

import numpy as np
import torch

from benchmark_models import (
    ARTIFACTS, CHECKPOINTS, ROOT, add_common_arguments, digest, input_images,
    measure_cuda, read_json, write_json,
)


def weight_cache(method):
    root = CHECKPOINTS / "lightglue"
    manifest = read_json(root / "weights.json")
    pair = manifest["methods"][method]
    for entry in pair:
        path = root / "checkpoints" / entry["filename"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Checkpoint does not match its recorded digest: {path}")
    torch.hub.set_dir(str(root))
    return manifest["source_commit"], pair


def open_superpoint(cap, checkpoint):
    from lightglue.utils import Extractor

    source = ROOT / "third_party" / "SuperPoint" / "superpoint_pytorch.py"
    if digest(source) != checkpoint["code_sha256"]:
        raise ValueError(f"SuperPoint source does not match the pinned code: {source}")
    spec = importlib.util.spec_from_file_location("superpoint_open", source)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    weights = CHECKPOINTS / "lightglue" / "checkpoints" / checkpoint["filename"]

    class OpenSuperPoint(Extractor):
        default_conf = {}
        preprocess_conf = {}

        def __init__(self):
            super().__init__()
            self.model = upstream.SuperPoint(max_num_keypoints=cap, detection_threshold=0.0)
            self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))

        def forward(self, data):
            return {name: torch.stack(items) for name, items in self.model(data).items()}

    return OpenSuperPoint()


@torch.inference_mode()
def run(args):
    from lightglue import ALIKED, DISK, SuperPoint, LightGlue
    from lightglue.utils import load_image

    torch.cuda.init()
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    source_commit, weights = weight_cache(args.method)
    manifest = read_json(args.inputs)
    rows = input_images(manifest, manifest["local_pair_ids"])
    images = [load_image(Path(row["absolute_path"])) for row in rows]
    torch.manual_seed(2026)
    use_autocast = args.precision == "fp16"
    output_dir = ARTIFACTS / "lightglue"
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = []

    for cap in args.keypoints:
        if args.method == "aliked":
            extractor = ALIKED(max_num_keypoints=cap, detection_threshold=0.0)
        elif args.method == "disk":
            extractor = DISK(max_num_keypoints=cap)
        elif args.method == "superpoint-open":
            extractor = open_superpoint(cap, weights[0])
        else:
            extractor = SuperPoint(max_num_keypoints=cap)
        extractor = extractor.eval().to("cuda")
        matcher_features = "superpoint" if args.method == "superpoint-open" else args.method
        matcher = LightGlue(features=matcher_features, flash=False, mp=False).eval().to("cuda")

        def infer():
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_autocast):
                features = [extractor.extract(image.to("cuda"), resize=args.resize) for image in images]
            for feature in features:
                feature["descriptors"] = feature["descriptors"].float()
                feature["keypoints"] = feature["keypoints"].float()
            result = matcher({"image0": features[0], "image1": features[1]})
            arrays = {
                "matches": result["matches"][0].cpu().numpy(),
                "match_scores": result["scores"][0].float().cpu().numpy(),
            }
            for index, feature in enumerate(features):
                for key in ("keypoints", "keypoint_scores", "descriptors"):
                    arrays[f"{key}_{index}"] = feature[key][0].float().cpu().numpy()
            return arrays

        arrays, timing = measure_cuda(infer, args.warmup, args.repeats)
        for key, array in arrays.items():
            if not np.isfinite(array).all():
                raise ValueError(f"{args.method} {args.precision} cap={cap}: non-finite {key}")
        counts = [len(arrays[f"keypoints_{index}"]) for index in range(2)]
        matches, scores = arrays["matches"], arrays["match_scores"]
        if matches.shape != (len(scores), 2) or any(count > cap for count in counts):
            raise ValueError(f"Unexpected keypoint/match shapes: {counts}, {matches.shape}, {scores.shape}")
        if matches.size and (matches.min() < 0 or (matches >= counts).any()):
            raise ValueError("A match index is outside the original keypoint arrays")
        if scores.size and (scores.min() < 0 or scores.max() > 1):
            raise ValueError("A match confidence is outside [0, 1]")

        artifact = output_dir / f"{args.method}_{args.precision}_{cap}.npz"
        np.savez_compressed(artifact, image_ids=np.array(manifest["local_pair_ids"]), **arrays)
        case = {
            "keypoint_cap": cap, "keypoints": counts, "match_count": len(matches),
            "confidence": {
                "min": float(scores.min()), "mean": float(scores.mean()), "max": float(scores.max()),
            } if scores.size else None,
            "finite": True, "cuda_architecture_error": False, "artifact": str(artifact), **timing,
        }
        print(case, flush=True)
        cases.append(case)
        del matcher, extractor
        torch.cuda.empty_cache()

    write_json(args.metrics or output_dir / f"{args.method}_{args.precision}.json", {
        "model": args.method, "lightglue_commit": source_commit, "weights": weights,
        "image_ids": manifest["local_pair_ids"], "resize_long_edge": args.resize,
        "extractor_precision": "fp16 autocast" if use_autocast else "fp32",
        "matcher_features": matcher_features, "matcher_precision": "fp32",
        "flash": False, "mp": False, "compiled": False,
        "gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
        "timed_scope": "CPU tensor to CUDA, extract each image, match, and copy result arrays to CPU",
        "cases": cases,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--method", choices=("aliked", "disk", "superpoint-open", "superpoint"), required=True)
    parser.add_argument("--keypoints", type=int, nargs="+", default=[512, 1024])
    parser.add_argument("--resize", type=int, default=640)
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1 or args.resize < 1 or min(args.keypoints) < 1:
        parser.error("specify nonnegative warmup and positive repeats, resize, and keypoint caps")
    run(args)


if __name__ == "__main__":
    main()
