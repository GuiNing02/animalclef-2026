"""Train a Fit-only SupCon head on cached Mega-L and evaluate it on Calib."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F

import identity_evaluation
from artifact_layout import artifact_dir
from global_embeddings import cuda, load_json, sha256_file, store_json
from benchmark_graphs import Evidence, BenchmarkCache
from graph_ablation import evaluate_graph
from candidate_graph import LYNX, components
from benchmark_embeddings import aligned_embeddings, fixed_components, local_scores, retrieval, similarities, with_cosine
from development_protocol import ROOT, round1_cohort, split_audit


class Projection(nn.Sequential):
    def __init__(self, source_dim, dimension):
        super().__init__(nn.Linear(source_dim, dimension, bias=False), nn.BatchNorm1d(dimension))

    def forward(self, embedding):
        return F.normalize(super().forward(embedding), dim=1)


class IdentityBatches:
    """Visit each eligible identity once per epoch, with hard neighbors and side-balanced positives."""

    def __init__(self, images, embeddings, spec):
        if spec["identities_per_batch"] < 2 or spec["images_per_identity"] < 2 or spec["hard_neighbor_pool"] < 1:
            raise ValueError("SupCon needs at least two identities and two images per identity")
        self.spec = spec
        self.rng = np.random.default_rng(spec["seed"])
        self.images = images
        self.groups = {label: group.index.to_numpy(dtype=int) for label, group in images.groupby("identity", sort=True)
                       if len(group) >= 2}
        self.labels = list(self.groups)
        if len(self.groups) < 2:
            raise ValueError("SupCon needs two identities with more than one image")
        self.components = images.component.to_numpy()
        self.poses = images.orientation.to_numpy()
        self.target = pd.Categorical(images.identity).codes.astype(np.int64)
        self.component = pd.Categorical(images.component).codes.astype(np.int64)
        unit_center = np.stack([embeddings[self.groups[label]].mean(axis=0) for label in self.labels])
        unit_center /= np.maximum(np.linalg.norm(unit_center, axis=1, keepdims=True), 1e-12)
        similarity = unit_center @ unit_center.T
        group_component = np.array([self.components[self.groups[label][0]] for label in self.labels])
        self.hard_order = [
            [other for other in np.argsort(-row, kind="stable") if group_component[other] != group_component[idx]]
            for idx, row in enumerate(similarity)
        ]
        if not any(self.hard_order):
            raise ValueError("SupCon needs known negatives from another duplicate component")

    def sample_images(self, label):
        indices = self.groups[label]
        poses = self.poses[indices]
        chosen = []
        for pose in ("left", "right"):
            select = indices[poses == pose]
            if len(select):
                chosen.append(int(self.rng.choice(select)))
        remaining = np.setdiff1d(indices, chosen, assume_unique=True)
        count = min(len(remaining), self.spec["images_per_identity"] - len(chosen))
        chosen.extend(self.rng.choice(remaining, size=count, replace=False).tolist())
        return chosen

    def epoch(self):
        ordered = self.rng.permutation(len(self.labels)).tolist()
        available = set(ordered)
        batch_size = self.spec["identities_per_batch"]
        for at in range(0, len(ordered), batch_size):
            remaining_count = len(ordered) - at
            size = min(batch_size, remaining_count)
            if remaining_count == batch_size + 1:
                size += 1
            if not available:
                break
            roster, mined = [], 0
            while len(roster) < size:
                anchor = next(idx for idx in ordered if idx in available)
                available.remove(anchor)
                roster.append(anchor)
                if len(roster) < size:
                    eligible = [idx for idx in self.hard_order[anchor] if idx in available]
                    if eligible:
                        negative = int(self.rng.choice(eligible[:self.spec["hard_neighbor_pool"]]))
                        available.remove(negative)
                        roster.append(negative)
                        mined += 1
            indices = []
            cross = 0
            for idx in roster:
                chosen = self.sample_images(self.labels[idx])
                cross += int({"left", "right"} <= set(self.poses[chosen]))
                indices.extend(chosen)
            yield np.asarray(indices), {"identities": len(roster), "cross_view_identities": cross, "mined_negatives": mined}


def supcon_loss(embedding, labels, components, temperature):
    pair_scores = (embedding @ embedding.T) / temperature
    diagonal = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    positives = labels[:, None].eq(labels[None, :]) & ~diagonal
    # A pHash-linked pair with different labels is uncertain, so it supplies no repulsive evidence.
    allowed = (positives | components[:, None].ne(components[None, :])) & ~diagonal
    support = positives.sum(dim=1)
    if not torch.all(support > 0):
        raise ValueError("Every sampled image needs a distinct positive image")
    log_sum = torch.logsumexp(pair_scores.masked_fill(~allowed, -torch.inf), dim=1)
    positive_mean = (pair_scores * positives).sum(dim=1) / support
    weights = (support + 1).reciprocal()
    return ((log_sum - positive_mean) * weights).sum() / weights.sum()


def train(images, embeddings, spec, out):
    cuda()
    if embeddings.shape[0] != len(images) or not images.partition.eq("fit").all():
        raise ValueError("Training requires aligned Fit-only features")
    torch.manual_seed(spec["seed"])
    torch.set_float32_matmul_precision("highest")
    batches = IdentityBatches(images, embeddings, spec)
    model = Projection(embeddings.shape[1], spec["dimension"]).cuda().float()
    features = torch.as_tensor(embeddings, dtype=torch.float32, device="cuda")
    labels = torch.as_tensor(batches.target, device="cuda")
    component = torch.as_tensor(batches.component, device="cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["learning_rate"], weight_decay=spec["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=spec["epochs"])
    history = []
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(spec["epochs"]):
        losses, sampled = [], defaultdict(int)
        model.train()
        for indices, detail in batches.epoch():
            idx = torch.as_tensor(indices, device="cuda")
            optimizer.zero_grad(set_to_none=True)
            output = model(features[idx])
            loss = supcon_loss(output, labels[idx], component[idx], spec["temperature"])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite SupCon loss")
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
            for name, count in detail.items():
                sampled[name] += count
        scheduler.step()
        value = torch.stack(losses).mean().item()
        item = {"epoch": epoch + 1, "mean_loss": value, "batches": len(losses), **sampled}
        history.append(item)
        print(f"epoch {epoch+1:02d} loss={value:.5f} identities={item['identities']} "
              f"left/right={item['cross_view_identities']} hard_neighbors={item['mined_negatives']}", flush=True)
    torch.cuda.synchronize()
    model_path = out / "lynx_projection.safetensors"
    save_file({key: tensor.detach().cpu().contiguous() for key, tensor in model.state_dict().items()}, model_path)
    details = {
        "seconds": perf_counter() - start, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "precision": "FP32", "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "model_sha256": sha256_file(model_path), "epochs": history, "projection_parameters": sum(p.numel() for p in model.parameters()),
        "eligible_identities": len(batches.groups),
        "eligible_images": sum(len(group) for group in batches.groups.values()),
        "source_feature_dimension": embeddings.shape[1],
    }
    store_json(out / "training.json", details)
    return model.eval(), details


@torch.inference_mode()
def project_dev(model, mega, indices, spec):
    results = []
    for start in range(0, len(indices), spec["projection_batch_size"]):
        rows = indices[start:start + spec["projection_batch_size"]]
        results.append(model(torch.as_tensor(mega[rows], device="cuda", dtype=torch.float32)).cpu().numpy())
    result = np.concatenate(results)
    if result.dtype != np.float32 or not np.allclose(np.linalg.norm(result, axis=1), 1, atol=1e-5):
        raise ValueError("Non-unit or non-FP32 projection output")
    return result


def raw_pairs(matrix, pairs, view):
    a, b = view["a"], view["b"]
    use = pairs.pair_sample.ne("").to_numpy() & view["query"][a] & view["query"][b]
    y = pairs.same_id.to_numpy()[use]
    scores = matrix[a[use], b[use]]
    return {"pairs": len(y), "positives": int(y.sum()), "roc_auc": float(roc_auc_score(y, scores)),
            "average_precision": float(average_precision_score(y, scores))}


def evaluate(project, context, arrays, learned, fit_full, data, pairs, embedding_config):
    fit, cal = data["fit"], data["calib"]
    case = context["species"][LYNX]["recommended_case"]
    cache = BenchmarkCache(artifact_dir(project, "identity_benchmark"), context["options"])
    _, old = cache.baseline_choices(LYNX)
    weight, spec = components(old, case["model"])
    sources = fixed_components(cache, project, LYNX, spec)
    view = {p: identity_evaluation.world(rows, pairs[p], arrays["DINOv2"]) for p,rows in data.items()}
    local, local_sample, provenance = local_scores(fit_full, pairs["calib"], view["calib"], sources)
    # Repeat the embedding benchmark reference with the same topology, Fit pair sample and legacy cutoff.
    bank = {}
    for role, rows in data.items():
        original = similarities({key: arrays[key] for key in ("DINOv2", "Mega-L")}, rows)
        original["DINOv2 + Mega-L"] = .5 * (original["DINOv2"] + original["Mega-L"])
        embedded = learned.loc[rows.image_index].to_numpy()
        original["SupCon-256"] = np.clip(embedded @ embedded.T, -1., 1.)
        bank[role] = original

    trials = {}
    for name, raw in bank["calib"].items():
        f = with_cosine(pairs["fit"], view["fit"], bank["fit"][name])
        c = with_cosine(pairs["calib"], view["calib"], raw)
        predict, params = identity_evaluation.fit_calibration(f, "dino", "logistic")
        dense = predict(None,raw).reshape(raw.shape)
        vals = predict(c)
        for fused in (False, True):
            if fused and name not in ("Mega-L", "SupCon-256", "DINOv2"):
                continue
            display = name + (" + ALIKED" if fused else "")
            matrix = weight * dense + local if fused else dense
            probs = weight * vals + local_sample if fused else vals
            score, _ = evaluate_graph(cal, pairs["calib"], view["calib"], Evidence(matrix, probs),
                                      {**case, "model": display})
            raw_rank = retrieval(raw, cal, LYNX, embedding_config["retrieval_k"])
            fused_rank = retrieval(matrix, cal, LYNX, embedding_config["retrieval_k"]) if fused else None
            trials[display] = {"raw_global_retrieval": raw_rank, "raw_pairs": raw_pairs(raw, pairs["calib"], view["calib"]),
                               "combined_retrieval": fused_rank, "clustering": score, "global_fit": params}
            result = score["scores"]["mixed_query"]["clustering"]
            ranking = fused_rank or raw_rank
            print(f"{display:27s} Top-1={ranking['known']['top1']:.4f} "
                  f"cross={ranking['cross_view']['top1']:.4f} ARI={result['ari']:.5f}", flush=True)
    # Compare against persisted embedding benchmark results to detect changes in the comparison protocol.
    embedding_trials = load_json(artifact_dir(project, "embedding_benchmark") / "round1/summary.json")["species"][LYNX]["trials"]
    for trial, base in [
        ("Mega-L", "Mega-L"), ("DINOv2 + Mega-L", "DINOv2+Mega-L"),
        ("Mega-L + ALIKED", "Mega-L + baseline-local"), ("DINOv2 + ALIKED", "DINOv2 + baseline-local"),
    ]:
        if trials[trial]["clustering"]["scores"] != embedding_trials[base]["clustering"]["scores"]:
            raise ValueError(f"embedding benchmark control changed for {trial}")
    return {"trials": trials, "local_evidence": provenance,
            "embedding_reference_replayed": True, "threshold": case["threshold"], "clustering": case["clustering"]}


def run(project, out):
    config = load_json(ROOT / "configs/species_benchmark.json")
    if config["dtype"] != "fp32" or config["miewid"] != "disabled":
        raise ValueError("Only FP32 without MiewID is allowed")
    dev, audit = split_audit(project, config)
    spec = config["lynx"]
    if out.exists():
        raise FileExistsError(out)
    embedding_dir = artifact_dir(project, "embedding_benchmark")
    context = load_json(artifact_dir(project, "graph_ablation") / "official_only_v1/frozen_config.json")
    cache = BenchmarkCache(artifact_dir(project, "identity_benchmark"), context["options"])
    arrays, provenance = aligned_embeddings(project, embedding_dir, cache)
    if provenance != load_json(embedding_dir / "round1/summary.json")["embedding_sha256"]:
        raise ValueError("Input embedding hashes differ from embedding benchmark")
    data, pairs, hashes = {}, {}, {}
    for role in ("fit", "calib"):
        data[role], pairs[role], hashes[role] = round1_cohort(project, dev, LYNX, role)
    dev = dev[dev.dataset.eq(LYNX)]
    fit_full = dev[dev.partition.eq("fit")].drop_duplicates(["identity", "sha256"]).reset_index(drop=True)
    train_array = arrays["Mega-L"][fit_full.image_index]
    out.mkdir(parents=True)
    store_json(out / "split_audit.json", audit)
    store_json(out / "run_config.json", config)
    model, training = train(fit_full, train_array, spec, out)
    indices = dev.image_index.to_numpy()
    features = project_dev(model, arrays["Mega-L"], indices, spec)
    np.save(out / "projection_l2.npy", features, allow_pickle=False)
    dev[["image_index", "image_id", "partition"]].to_csv(out / "projection_rows.csv", index=False)
    learned = pd.DataFrame(features, index=indices)
    results = evaluate(project, context, arrays, learned, fit_full, data, pairs,
                       load_json(ROOT / "configs/embedding_benchmark.json"))
    calib = data["calib"]
    store_json(out / "evaluation.json", {
        **results, "assignment_sha256": audit["assignment_sha256"], "source_embeddings_sha256": provenance,
        "source_cohort_sha256": hashes, "confirm_scored": False, "official_inference": False,
        "calib": {"images": len(calib), "identities": int(calib.identity.nunique()),
                  "gallery": int(calib.role.eq("gallery").sum()), "queries": int(calib.role.eq("query").sum())},
        "projection_sha256": sha256_file(out / "projection_l2.npy"),
        "model_sha256": training["model_sha256"],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--run", default="lynx_supcon_v1")
    args = parser.parse_args()
    if Path(args.run).name != args.run or args.run in ("", ".", ".."):
        parser.error("Choose a simple run name")
    run(args.project.resolve(), artifact_dir(args.project.resolve(), "species_benchmark") / args.run)
