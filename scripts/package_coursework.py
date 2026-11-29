"""Assemble the course ZIP with audited sources, submitted predictions, and document outputs."""
import argparse
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

from artifact_layout import artifact_dir
from global_embeddings import load_json, sha256_file, store_json
from replay_submission import verify_csv

ROOT = Path(__file__).resolve().parents[1]

CPU_REQUIREMENTS = """# CPython 3.10, Linux x86-64; scoring and cache-only replay.
numpy==1.26.4
pandas==2.3.3
scipy==1.15.3
scikit-image==0.25.2
scikit-learn==1.7.2
h5py==3.15.1
opencv-python-headless==4.11.0.86
Pillow==12.3.0
matplotlib==3.10.9
lightgbm==3.3.5
safetensors==0.8.0
# The existing tests also import torch. CPU wheels suffice for the tests.
--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.5.1+cpu
torchvision==0.20.1+cpu
"""


def download_links(out):
    weights=load_json(ROOT/"checkpoints/lightglue/weights.json")
    dino=load_json(ROOT/"configs/benchmark_official.json")["dinov2"]
    mega=load_json(ROOT/"configs/embedding_benchmark.json")["mega"]
    archive=out/"AnimalCLEF2026_FinalModels.zip"
    lines=[
      "# Model Downloads",
      "",
      f"Bundle `{archive.name}`",
      "",
      "教师可访问的网盘下载链接　________________________________",
      "",
      "提取码（如需）　________________________________",
      "",
      "课程交付版另附模型 ZIP。请将该 ZIP 上传至网盘并在这里填写真实下载链接，提交前以教师权限检查可访问性。",
      "",
      f"ZIP SHA-256 `{sha256_file(archive)}`",
      "",
      "解压后进入 `final_models/`，执行 `sha256sum -c SHA256SUMS`。"
      "将该目录作为 `replay_submission.py replay --models` 的输入。",
      "",
      "项目拟合件包括猞猁 Logistic 系数与标准化参数、海龟 LightGBM 以及蝾螈保存的全局和局部 isotonic 校准器。"
      "角蜥采用固定的几何支持评分，无拟合权重。注册表包含特征列顺序、候选、图库、聚类阈值和缓存哈希。",
      "",
      "## 第三方权重来源",
      "",
      "第三方权重由下列发布者提供。请核对 revision 和文件 SHA-256，并遵守上游许可。",
      "",
      "| 部件 | 上游版本与许可 | SHA-256 |",
      "| --- | --- | --- |",
      f"| [DINOv2 ViT-B/14]({dino['weights']}) | `{dino['revision']}` · Apache-2.0 | `{dino['checkpoint_sha256']}` |",
    ]
    for s,m in mega.items():
        url=f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/{m['weights']}"
        lines.append(f"| [MegaDescriptor-{s}]({url}) | `{m['revision']}` · CC BY-NC 4.0 | `{m['sha256']}` |")
    for method, license_name in (("aliked","BSD-3-Clause source"), ("disk","Apache-2.0 source")):
        extractor, glue = weights["methods"][method]
        for name, m, lic in ((method.upper(),extractor,license_name),(f"LightGlue ({method.upper()})",glue,"Apache-2.0")):
            lines.append(f"| [{name}]({m['url']}) | `{m['revision']}` · {lic} | `{m['sha256']}` |")
    lines += ["", f"LightGlue 代码 revision 为 `{weights['source_commit']}`。"
              "提取器权重请遵循发布者条款。本地模型包只装入本项目拟合件，未重新打包第三方权重。",
              "", "## 评估范围", "",
              "MegaDescriptor 的海龟预训练来源存在数据重叠风险。使用范围为非商业课程项目。", ""]
    return "\n".join(lines)


def copy_checked(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,target)
    if sha256_file(source)!=sha256_file(target):
        raise ValueError(f"Copy verification failed: {target}")


def compose(project, raw, out):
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
    (code/"requirements.txt").write_text(CPU_REQUIREMENTS,encoding="utf-8")
    (code/"model_download_links.md").write_text(download_links(out),encoding="utf-8")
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
    print(f"{archive} ({len(contents)} files), SHA-256 {sha256_file(archive)}")
    store_json(out/"delivery_manifest.json",{
        "coursework_zip_sha256":sha256_file(archive),
        "models_zip_sha256":sha256_file(out/"AnimalCLEF2026_FinalModels.zip"),
        "files":{str(f.relative_to(out)):sha256_file(f) for f in contents},
        "submission_filename_on_kaggle":"submission1.csv",
        "submission_association":"User confirmed rename only, no content change",
        "metadata_fields":"Left blank at user request",
        "model_link":"Model ZIP delivered separately. Teacher-accessible URL is left for the user.",
    })


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",required=True,type=Path)
    p.add_argument("--raw",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    compose(a.project,a.raw,a.out)
