"""Benchmark the GPU models sequentially and collect their results."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from artifact_layout import artifact_dir

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = artifact_dir(ROOT, "gpu_validation")
CHECKPOINTS = ROOT / "checkpoints"
INPUTS = ARTIFACTS / "benchmarks" / "inputs.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def input_images(manifest, ids=None):
    records = manifest["images"]
    if ids is not None:
        by_id = {row["image_id"]: row for row in records}
        records = [by_id[image_id] for image_id in ids]
    for row in records:
        path = Path(row["absolute_path"])
        if digest(path) != row["sha256"]:
            raise ValueError(f"Image does not match the input manifest: {path}")
    return records


def measure_cuda(infer, warmup, repeats):
    import torch

    for _ in range(warmup):
        infer()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        output = infer()
        torch.cuda.synchronize()
        times.append((perf_counter() - start) * 1000)
    return output, {
        "samples_ms": times,
        "median_ms": statistics.median(times),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "warmup": warmup,
    }


def add_common_arguments(parser):
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--compare-fp16", action="store_true")
    parser.add_argument("--miewid", action="store_true", help="Include MiewID-msv3")
    parser.add_argument("--superpoint", action="store_true", help="Also include the Magic Leap variant")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup must be nonnegative and repeats must be positive")

    jobs = []
    if args.miewid:
        jobs.append(("miewid", "check_miewid.py", []))
    methods = ["aliked", "disk", "superpoint-open"]
    if args.superpoint:
        methods.append("superpoint")
    for method in methods:
        jobs.append((method, "check_lightglue.py", ["--method", method]))

    summary = []
    target = ARTIFACTS / "benchmarks"
    target.mkdir(parents=True, exist_ok=True)
    modes = ("fp32", "fp16") if args.compare_fp16 else ("fp32",)
    for precision in modes:
        for name, script, extra in jobs:
            label = f"{name}_{precision}"
            metrics = target / f"{label}.json"
            log = target / f"{label}.log"
            command = [
                sys.executable, "-u", str(ROOT / "scripts" / script), *extra,
                "--inputs", str(args.inputs.resolve()), "--precision", precision,
                "--warmup", str(args.warmup), "--repeats", str(args.repeats),
                "--metrics", str(metrics),
            ]
            print(f"Running {label}", flush=True)
            with log.open("w", encoding="utf-8") as file:
                file.write(f"$ {command!r}\n")
                file.flush()
                result = subprocess.run(command, cwd=ROOT, stdout=file, stderr=subprocess.STDOUT)
            record = {
                "model": name, "precision": precision, "exit_code": result.returncode,
                "log": str(log.relative_to(ROOT)),
            }
            if result.returncode == 0:
                record["metrics"] = read_json(metrics)
            else:
                tail = log.read_text(encoding="utf-8").splitlines()[-12:]
                record["error_tail"] = tail
                print("\n".join(tail), file=sys.stderr, flush=True)
            summary.append(record)
            write_json(target / "summary.json", {
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "runs": summary,
            })
    if any(run["exit_code"] for run in summary):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
