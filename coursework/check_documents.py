"""Audit the final course PDF and the rendered editable deck."""
import argparse
from pathlib import Path
import re
from zipfile import ZipFile

import fitz
from PIL import Image, ImageDraw
from pptx import Presentation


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
    assert len(preview) == len(slides.slides) == 12
    assert abs(slides.slide_width/slides.slide_height - 16/9)<.01
    with ZipFile(out/"presentation.pptx") as archive:
        original=screenshot.read_bytes()
        assert any(archive.read(name)==original for name in archive.namelist() if name.startswith("ppt/media/"))
    normalize = lambda value: re.sub(r"\s+", "", value)
    chronological = re.compile(r"\bphase\s*\d+\b|工程迭代|开发阶段|版本对比", re.IGNORECASE)
    for index,(slide,page) in enumerate(zip(slides.slides,preview),1):
        rendered = page.get_text()
        body = normalize(rendered)
        assert not chronological.search(rendered), index
        notes=slide.notes_slide.notes_text_frame.text
        assert len(notes) > 30 and re.search(r"[\u3400-\u9fff]", notes)
        assert not chronological.search(notes), index
        assert "\ufffd" not in body
        for shape in slide.shapes:
            assert shape.left>=0 and shape.top>=0
            assert shape.left+shape.width<=slides.slide_width and shape.top+shape.height<=slides.slide_height
            if shape.has_text_frame and normalize(shape.text):
                assert normalize(shape.text) in body,(index,shape.text)
        print(f"Slide {index:02d}: all native text rendered, Chinese notes present")
    assert any(all(score in normalize(p.get_text()) for score in ("0.57086", "0.51987")) for p in preview)
    for title in ("数据分析", "不同物种使用不同的身份线索", "局限与风险", "误差分析"):
        assert any(normalize(title) in normalize(p.get_text()) for p in preview), title
    contact(preview,out/"rendered/slides_contact.png",3,.383,"Slide")

    report=fitz.open(out/"report.pdf")
    assert 6<=len(report)<=9
    assert all(p.rect.width==612 and p.rect.height==792 for p in report)
    text="\n".join(page.get_text() for page in report)
    assert not chronological.search(text)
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
    print("Content: data analysis, methods, evaluation and limitations present, with no numbered development phases")
    print(f"Report: {len(report)} pages, CVPR Times-family text, actual score screenshot, and contribution statement")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--screenshot",required=True,type=Path)
    args=parser.parse_args()
    audit(args.out,args.screenshot)
