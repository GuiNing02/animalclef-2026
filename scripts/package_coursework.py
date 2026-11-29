"""Assemble the course ZIP with audited sources, submitted predictions, and document outputs."""
import argparse
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

from artifact_layout import artifact_dir
from global_embeddings import sha256_file, store_json
from replay_submission import verify_csv

ROOT = Path(__file__).resolve().parents[1]

def download_links():
    return """# 模型来源

课程模型包包含猞猁的 Logistic 评分参数、海龟的 LightGBM 模型、蝾螈的校准参数以及角蜥的固定规则。解压后，使用 `final_models/` 作为预测重放命令的 `--models` 参数。

| 模型 | 来源与许可 |
| --- | --- |
| DINOv2 ViT-B/14 | [DINOv2](https://github.com/facebookresearch/dinov2)，参照发布者许可 |
| MegaDescriptor-T-224 与 MegaDescriptor-L-384 | [Mega-T](https://huggingface.co/BVRA/MegaDescriptor-T-224) · [Mega-L](https://huggingface.co/BVRA/MegaDescriptor-L-384)，权重为 CC BY-NC 4.0 |
| ALIKED 与 DISK | [ALIKED](https://github.com/Shiaoming/ALIKED) · [DISK](https://github.com/cvlab-epfl/disk)，提取器权重按发布者条款使用 |
| LightGlue | [LightGlue](https://github.com/cvg/LightGlue)，参照发布者许可 |

上游预训练权重及提取后的特征另存，模型包提供最终评分所需的拟合参数。海龟结果需结合 MegaDescriptor 的潜在预训练数据重叠风险解读。
"""


def copy_checked(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,target)
    if sha256_file(source)!=sha256_file(target):
        raise ValueError(f"Copy verification failed: {target}")


def compose(project, raw, out):
    model_archive = out / "AnimalCLEF2026_FinalModels.zip"
    if not model_archive.is_file():
        raise FileNotFoundError(model_archive)
    course = out/"coursework_final"
    code = course/"project"
    code.mkdir(parents=True,exist_ok=True)
    for doc in ("report.pdf","presentation.pptx"):
        copy_checked(out/doc,course/doc)
    release_dir=artifact_dir(project, "release_evaluation")
    source=release_dir/"official/submission/submission.csv"
    verify_csv(raw,source)
    copy_checked(source,code/"submission.csv")
    copy_checked(ROOT/"coursework/project_README.md",code/"README.md")
    copy_checked(ROOT/"requirements.txt",code/"requirements-gpu.txt")
    copy_checked(ROOT/"requirements-replay.txt", code/"requirements.txt")
    (code/"model_download_links.md").write_text(download_links(),encoding="utf-8")
    for folder, pattern in (("scripts","*.py"),("configs","*.json"),("tests","*.py"),("compatibility","*.json")):
        for file in sorted((ROOT/folder).rglob(pattern)):
            copy_checked(file,code/file.relative_to(ROOT))
    copy_checked(ROOT/"checkpoints/lightglue/weights.json", code/"checkpoints/lightglue/weights.json")
    for name in ("LICENSE.txt","superpoint_pytorch.py"):
        file=ROOT/"third_party/SuperPoint"/name
        copy_checked(file, code/file.relative_to(ROOT))
    contents=sorted(path for path in course.rglob("*") if path.is_file())
    archive=out/"AnimalCLEF2026_Coursework.zip"
    with ZipFile(archive,"w",compression=ZIP_DEFLATED,compresslevel=9) as z:
        for f in contents:
            z.write(f,f.relative_to(out))
    with ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("Coursework archive is corrupt")
    print(f"{archive.name}: {len(contents)} files")
    store_json(out/"delivery_manifest.json", {
        "coursework_archive": archive.name,
        "report": "coursework_final/report.pdf",
        "presentation": {"file": "coursework_final/presentation.pptx", "slides": 10},
        "submission": "coursework_final/project/submission.csv",
        "reproduction_guide": "coursework_final/project/README.md",
        "model_sources": "coursework_final/project/model_download_links.md",
        "separate_model_bundle": model_archive.name,
    })


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",required=True,type=Path)
    p.add_argument("--raw",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    compose(a.project,a.raw,a.out)
