"""Benchmark the audited, revision-pinned MiewID-msv3 on real wildlife images."""

import argparse
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from benchmark_gpu_models import (
    ARTIFACTS, CHECKPOINTS, add_common_arguments, digest, input_images,
    measure_cuda, read_json, write_json,
)


REPO = "conservationxlabs/miewid-msv3"
REVISION = "4f1d7f2b521149e5fe34bb85f377248ce9971a7d"
CACHE = CHECKPOINTS / "miewid-msv3"
REVIEWED_FILES = {
    "config.json": "be4daa421d2d6781a71ca6ae2ea86732afec823aaeb9166311acf56066cc7464",
    "configuration_miewid.py": "61cdc49f3df558105e7cced133cc05f423cbfff744cec4fc87c8f65447dfdeba",
    "heads.py": "7581dc405a3d68f14779fbc8d2b2ee9aa2e4116bc1f53422410d2509095c6737",
    "modeling_miewid.py": "09ef802d44b528acb4848199ef5403dff3b9ac7a7d1c1c4af254f0c84aae5bd7",
}
PREPROCESS = transforms.Compose([
    transforms.Resize((440, 440)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_model():
    os.environ["HF_MODULES_CACHE"] = str(CACHE / "modules")
    import timm
    from huggingface_hub import snapshot_download
    from transformers import AutoModel

    snapshot = Path(snapshot_download(
        REPO,
        revision=REVISION,
        cache_dir=CACHE / "hub",
        allow_patterns=[*REVIEWED_FILES, "model.safetensors"],
    ))
    for name, expected in REVIEWED_FILES.items():
        if digest(snapshot / name) != expected:
            raise ValueError(f"Unreviewed model file: {name} at {REVISION}")

    create_model = timm.create_model

    def create_backbone(name, *args, **kwargs):
        if name == "efficientnetv2_rw_m":
            # The MiewID checkpoint supplies the entire backbone.
            kwargs["pretrained"] = False
        return create_model(name, *args, **kwargs)

    with patch.object(timm, "create_model", create_backbone):
        model, loading = AutoModel.from_pretrained(
            REPO,
            revision=REVISION,
            code_revision=REVISION,
            cache_dir=CACHE / "hub",
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=True,
            output_loading_info=True,
        )

    missing = [name for name in loading["missing_keys"] if not name.startswith("final.")]
    if missing or loading["mismatched_keys"] or loading["error_msgs"]:
        raise RuntimeError(f"Checkpoint did not restore the embedding model: {loading}")
    provenance = {
        "repository": REPO, "revision": REVISION, "reviewed_file_sha256": REVIEWED_FILES,
        "checkpoint": str(snapshot / "model.safetensors"),
        "checkpoint_sha256": digest(snapshot / "model.safetensors"),
        "backbone": model.config.model_name,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "loading_info": loading,
    }
    write_json(CACHE / "revision.json", provenance)
    return model.eval().to("cuda"), provenance


@torch.inference_mode()
def run(args):
    images = input_images(read_json(args.inputs))
    if len(images) < max(args.batches):
        raise ValueError(f"The manifest has {len(images)} images, need {max(args.batches)}")
    torch.cuda.init()
    model, provenance = load_model()
    output_dir = ARTIFACTS / "miewid"
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = []

    for count in args.batches:
        tensors = []
        ids = [row["image_id"] for row in images[:count]]
        for row in images[:count]:
            with Image.open(row["absolute_path"]) as source:
                tensors.append(PREPROCESS(source.convert("RGB")))
        batch = torch.stack(tensors)

        def infer():
            data = batch.to("cuda")
            with torch.autocast("cuda", dtype=torch.float16, enabled=args.precision == "fp16"):
                result = model(data)
            return result.float().cpu().numpy(), str(result.dtype)

        (embeddings, output_dtype), timing = measure_cuda(infer, args.warmup, args.repeats)
        if embeddings.shape != (count, 2152):
            raise ValueError(f"Unexpected MiewID shape for batch {count}: {embeddings.shape}")
        if not np.isfinite(embeddings).all() or (np.linalg.norm(embeddings, axis=1) == 0).any():
            raise ValueError(f"Non-finite or zero-length MiewID embedding for batch {count}")

        artifact = output_dir / f"embeddings_{args.precision}_batch{count}.npy"
        np.save(artifact, embeddings, allow_pickle=False)
        write_json(artifact.with_suffix(".json"), {"image_ids": ids, "revision": REVISION})
        case = {
            "batch_size": count, "image_ids": ids, "shape": embeddings.shape,
            "embedding_dim": embeddings.shape[1], "finite": True, "output_dtype": output_dtype,
            "median_ms_per_image": timing["median_ms"] / count, "artifact": str(artifact), **timing,
        }
        reference = output_dir / f"embeddings_fp32_batch{count}.npy"
        if args.precision == "fp16" and reference.exists():
            metadata = read_json(reference.with_suffix(".json"))
            if metadata == {"image_ids": ids, "revision": REVISION}:
                baseline = np.load(reference, allow_pickle=False)
                cosine = np.sum(embeddings * baseline, axis=1) / (
                    np.linalg.norm(embeddings, axis=1) * np.linalg.norm(baseline, axis=1)
                )
                case["fp32_cosine_min"] = float(np.clip(cosine, -1, 1).min())
        print(case, flush=True)
        cases.append(case)
        del batch, tensors
        torch.cuda.empty_cache()

    write_json(args.metrics or output_dir / f"{args.precision}.json", {
        "model": provenance, "precision": args.precision, "gpu": torch.cuda.get_device_name(),
        "capability": torch.cuda.get_device_capability(), "input_size": [440, 440],
        "timed_scope": "preprocessed CPU batch to CUDA, inference, and embedding copy to CPU",
        "cases": cases,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1 or min(args.batches) < 1:
        parser.error("warmup must be nonnegative and batch sizes and repeats must be positive")
    run(args)


if __name__ == "__main__":
    main()
