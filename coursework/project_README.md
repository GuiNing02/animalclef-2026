# AnimalCLEF 2026 Course Project

This project assigns individual identities to animal photographs across four species. Global retrieval supplies candidate pairs and local geometric verification checks markings and textures. A query can match a labeled gallery identity or be grouped with other queries of a newly discovered individual. The 2,409-query submission scored **0.51987 Public ARI** and **0.57086 Private ARI** on Kaggle after the deadline. The author confirmed that the included `submission.csv` was renamed to `submission1.csv` for upload with unchanged contents.

| Species | Released scoring path | Local plan | Cluster cut |
| --- | --- | --- | --- |
| LynxID2025 | DINOv2 + Mega-T/L + ALIKED, multifeature Logistic | mean cosine Top-50, up to five gallery identities, two references per identity | Average 0.10 |
| SalamanderID2025 | DINOv2 0.25 + ALIKED spots 0.75, isotonic calibrators | general Top-5, cross-view Top-2, gallery Top-5 | Chinese Whispers 0.80 |
| SeaTurtleID2022 | Mega-L + ALIKED/DISK, LightGBM | mean DINOv2/Mega-T/Mega-L cosine Top-50 plus gallery | Chinese Whispers 0.25 |
| TexasHornedLizards | ALIKED/LightGlue, median confidence and affine support | all 37,401 pairs, no labeled gallery | Average 0.55 |

## Verify the included CSV

Download the competition data archive from the [official Kaggle task](https://www.kaggle.com/competitions/animal-clef-2026). Keep the archive as `animal-clef-2026.zip` and extract its `metadata.csv`, `sample_submission.csv`, and `images/` beside it. Preserve the original CSV bytes and row order. Set `RAW` to that directory.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/replay_submission.py verify --raw "$RAW" --csv submission.csv
PYTHONPATH=scripts python -B -m unittest discover -s tests -v
```

The verifier checks the original archive against the extracted metadata and sample, confirms every required image appears exactly once in sample order, validates each species cluster namespace, and checks the SHA-256. Expected digest:

```text
3b762d452f604b6da37a3b4d5896fa6c20f84185b2839a4f0f63cf1ddd6ed0b3
```

## Reproduce the submitted predictions

Unzip `AnimalCLEF2026_FinalModels.zip`. Verify the contents inside the extracted `final_models/` directory with `sha256sum -c SHA256SUMS`. The model registry includes the exact feature order, frozen gallery and candidate sets, learned parameters and graph thresholds. Third-party weight downloads, source revisions and hashes are listed in [model_download_links.md](model_download_links.md).

Set `CACHED_PROJECT` to the root of a workspace with the previously produced feature and match caches. The exact replay runs on CPU once the caches exist. It reconstructs all four species partitions, including the two retained routes, and runs the original CSV exporter.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 python scripts/replay_submission.py replay \
  --raw "$RAW" --project "$CACHED_PROJECT" --models ./final_models --out ./replayed
cmp submission.csv replayed/submission/submission.csv
```

Input caches and their SHA-256 values appear in `final_models/registry.json`. The substantial cache files are stored separately from this course archive.

| Required data | Producer and cache directory |
| --- | --- |
| Official DINOv2 row map and normalized embeddings | `global_embeddings.py extract/merge`, `artifacts/identity_benchmark/dinov2/official_only/` |
| MegaDescriptor-T/L train rows and normalized vectors | `extract_megadescriptor.py extract/merge`, `artifacts/embedding_benchmark/features/{T,L}/` |
| MegaDescriptor-T/L official query shards | `release_pipeline.py official`, `artifacts/release_evaluation/official/global/{Mega-T,Mega-L}/` |
| Earlier salamander and Texas ALIKED match caches | `local_matching.py extract/match` and `infer_baseline.py`, under `artifacts/identity_benchmark/pair_benchmark/official_only/` and `artifacts/candidate_ablation/official_only_v1/inference/work/` |
| Frozen lynx and turtle official local match tables | `release_pipeline.py official`, `artifacts/release_evaluation/official/matches/` |

For cache generation, install the pinned GPU dependencies from `requirements-gpu.txt`, place the publisher weight files in the engine's expected `checkpoints/` locations, and set the local dataset, split and project paths in the existing configs. Place the DINOv2 source under `third_party/dinov2` and the pinned LightGlue source under `third_party/LightGlue`. Install LightGlue with `python -m pip install --no-deps -e third_party/LightGlue`. The recorded environment used five TITAN X Pascal devices with CUDA 12.1 and FP32. Follow the identity benchmark, candidate ablation, embedding benchmark, and release instructions in the [repository experiment guide](https://github.com/GuiNing02/animalclef-2026/blob/main/docs/experiments.md) to generate the caches. The compatibility manifest included with the code also resolves the archived directory and field names. That workflow includes prior Fit/Calib steps. If a new GPU, different library build or rerun changes the generated feature bytes, keep it separate from the archived byte-exact replay. The delivered CSV can be verified independently of caches and weights.

## Model and benchmark sources

- [AnimalCLEF overview](https://www.imageclef.org/AnimalCLEF2026) and [Kaggle data](https://www.kaggle.com/competitions/animal-clef-2026).
- [WildlifeDatasets/MegaDescriptor](https://arxiv.org/abs/2311.09118), [DINOv2](https://arxiv.org/abs/2304.07193), [ALIKED](https://arxiv.org/abs/2304.03608), [DISK](https://arxiv.org/abs/2006.13566), and [LightGlue](https://github.com/cvg/LightGlue).
- [LightGBM](https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) and [Chinese Whispers](https://aclanthology.org/W06-3812/).

Follow the dataset and publisher terms. MegaDescriptor weights are CC BY-NC 4.0. Their turtle pretraining source may overlap with the evaluation dataset. The separate course model bundle contains only the final learned scoring parameters and release configuration. MiewID is disabled.
