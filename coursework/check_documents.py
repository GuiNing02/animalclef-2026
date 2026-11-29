"""Audit the final course PDF and the rendered editable deck."""
import argparse
import json
from pathlib import Path
import re
from zipfile import ZipFile

import fitz
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE


def contact(pdf, target, cols, scale, name):
    width = round(pdf[0].rect.width * scale) + 20
    height = round(pdf[0].rect.height * scale) + 35
    sheet = Image.new("RGB", (cols * width, ((len(pdf)+cols-1)//cols)*height), "#D6E0EC")
    draw = ImageDraw.Draw(sheet)
    for i, page in enumerate(pdf):
        pix = page.get_pixmap(matrix=fitz.Matrix(scale,scale), alpha=False)
        pos = (i%cols*width+10, i//cols*height+8)
        sheet.paste(Image.frombytes("RGB", (pix.width,pix.height), pix.samples), pos)
        draw.text((pos[0],pos[1]+pix.height+5),f"{name} {i+1}",fill="#183153")
    sheet.save(target)


def audit(out, screenshot):
    slides = Presentation(out/"presentation.pptx")
    preview = fitz.open(out/"rendered/presentation.pdf")
    assert len(preview) == len(slides.slides) == 10
    assert abs(slides.slide_width/slides.slide_height - 16/9)<.01
    with ZipFile(out/"presentation.pptx") as archive:
        original=screenshot.read_bytes()
        assert any(archive.read(name)==original for name in archive.namelist() if name.startswith("ppt/media/"))
    normalize = lambda value: re.sub(r"\s+", "", value)
    chronological = re.compile(r"\bphase\s*\d+\b|工程迭代|开发阶段|版本对比", re.IGNORECASE)
    engineering = re.compile(
        r"\b(?:GPU|Python|PyTorch|CUDA|HDF5|SHA-256)\b|显存|运行耗时|文件路径|缓存目录|模型下载|单元测试",
        re.IGNORECASE,
    )
    editorial = re.compile(
        r"/(?:home|mnt)/|[A-Z]:\\\\Users\\\\|/Users/|_{4,}|SHA(?:-?256|256sum)|"
        r"用户确认|按(?:照)?用户要求|用户提供|待用户填写|留待用户|"
        r"user[- ]provided|author confirmed|ChatGPT|Codex",
        re.IGNORECASE,
    )
    bodies = []
    for index, (slide, page) in enumerate(zip(slides.slides, preview), 1):
        rendered = page.get_text()
        body = normalize(rendered)
        assert not chronological.search(rendered), index
        notes=slide.notes_slide.notes_text_frame.text
        assert len(notes) > 30 and re.search(r"[\u3400-\u9fff]", notes)
        assert not chronological.search(notes), index
        assert not engineering.search(rendered + "\n" + notes), index
        assert not editorial.search(rendered + notes), index
        bodies.append(body)
        assert "\ufffd" not in body
        for shape in slide.shapes:
            assert shape.left>=0 and shape.top>=0
            assert shape.left+shape.width<=slides.slide_width and shape.top+shape.height<=slides.slide_height
            if shape.has_text_frame and normalize(shape.text):
                assert normalize(shape.text) in body,(index,shape.text)
        print(f"Slide {index:02d}: all native text rendered, Chinese notes present")
    data = json.loads(screenshot.with_name("figure_data.json").read_text(encoding="utf-8"))
    titles = (
        "多物种动物个体重识别",
        "四种动物具有不同的个体辨识难点",
        "全局检索与局部验证相结合的个体识别框架",
        "全局特征提取与候选检索",
        "局部纹理匹配与几何一致性验证",
        "综合匹配证据，形成动物个体身份",
        "独立验证表明，不同物种需要不同的识别策略",
        f'四物种提交取得 {data["score"]["private"]} Private ARI',
        "局部证据不足时，系统仍可能产生错误分组",
        "当前方法的局限与进一步改进方向",
    )
    for index, (title, body) in enumerate(zip(titles, bodies), 1):
        assert normalize(title) in body, (index, title)

    retrieval = tuple(f"{value:.2%}" for scores in data["retrieval"] for value in scores)
    confirm = tuple(f'{score["ari"]:.5f}' for scores in data["confirm"] for score in scores)
    plan = data["salamander_coverage"]["blend_50"]
    hits, total = plan["covered_top_side_positives"], plan["total_top_side_positives"]
    cases = data["qualitative"]
    checks = {
        2: ("13,074", "1,102", "2,409", "58.7%", "310/587", "8,729", "274"),
        3: ("Top-K", "只核验候选图对", "图对评分", "身份聚类", "图库身份锚定"),
        4: (*retrieval, f"{hits}/{total}", "7.8%", "诊断", "官方候选", "25 张", "55 张", "329 张"),
        5: tuple(f'{case["cached_matches"]} 个匹配 · {case["cached_affine_inliers"]} 个仿射内点'
                 for case in cases[1:3]),
        6: ("0.25 全局 + 0.75 局部", "角蜥", "固定几何评分"),
        7: (*confirm, "135 张 Query", "259 张 Query", "1,715 张 Query", "11 个身份",
            "117 个身份", "87 个身份", "保留固定斑点融合", "ARI 仅针对查询计算"),
        8: (data["score"]["private"], data["score"]["public"], "2,409", "赛后评估", "四物种汇总",
            "不代表正式比赛排名", "无法计算单物种线上 ARI"),
        9: tuple(f'{case["cached_matches"]} 个匹配 · {case["cached_affine_inliers"]} 个仿射内点'
                 for case in cases[4:6]),
    }
    for index, values in checks.items():
        for value in values:
            assert normalize(value) in bodies[index - 1], (index, value)

    for index, names in {
        1: ("overview.png",),
        5: ("case_2.png", "case_3.png"),
        8: (screenshot.name,),
        9: ("case_5.png", "case_6.png"),
    }.items():
        embedded = {shape.image.blob for shape in slides.slides[index - 1].shapes
                    if shape.shape_type == MSO_SHAPE_TYPE.PICTURE}
        assert all(screenshot.with_name(name).read_bytes() in embedded for name in names), (index, names)

    contact(preview,out/"rendered/slides_contact.png",3,.383,"Slide")

    report=fitz.open(out/"report.pdf")
    assert 6<=len(report)<=9
    assert all(p.rect.width==612 and p.rect.height==792 for p in report)
    text="\n".join(page.get_text() for page in report)
    assert not chronological.search(text)
    assert not engineering.search(text)
    assert not editorial.search(text)
    for excerpt in ("0.57086", "0.51987", "References", "Contribution statement", "after deadline",
                    "Data and Task", "Evaluation Protocol", "Limitations and Risks", "0.90144", "0.55118"):
        assert excerpt in text,excerpt
    for excerpt in ("Anonymous","First Author","Last Author","[?]"):
        assert excerpt not in text
    with Image.open(screenshot) as image:
        size=image.size
    assert any((img[2],img[3])==size for page in report for img in page.get_images())
    assert any("NimbusRomNo9L-Regu" in font[3] for page in report for font in page.get_fonts())
    contact(report,out/"rendered/report_contact.png",3,.465,"Page")
    print("Slides: 10 in the required order, editable text, original images, verified results and presentation-language checks passed")
    print(f"Report: {len(report)} pages, CVPR Times-family text, actual score screenshot, and contribution statement")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--screenshot",required=True,type=Path)
    args=parser.parse_args()
    audit(args.out,args.screenshot)
