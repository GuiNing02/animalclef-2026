"""Build the editable course presentation from the verified data and figures."""
import argparse
import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

NAVY, TEAL, GOLD, GRAY, RED = "183153", "007E80", "D89C3B", "56687C", "A84746"
WHITE, CLOUD, ICE, LINE = "FFFFFF", "F2F5FA", "E5F5F2", "D9E2ED"
FONT = "Noto Sans CJK SC"
WIDTH, HEIGHT = 13.333, 7.5


def color(hex_value):
    return RGBColor.from_string(hex_value)


def text(slide, x, y, w, h, message, size=18, ink=NAVY, bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    f = box.text_frame
    f.clear()
    f.word_wrap = True
    f.vertical_anchor = MSO_ANCHOR.MIDDLE
    f.margin_top = f.margin_bottom = f.margin_left = f.margin_right = Inches(0)
    for i, line in enumerate(message.split("\n")):
        p = f.paragraphs[0] if not i else f.add_paragraph()
        p.alignment = align
        p.space_after = Pt(0)
        p.line_spacing = 1.13
        run = p.add_run()
        run.text = line
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color(ink)
        ea = OxmlElement("a:ea")
        ea.set("typeface", FONT)
        run._r.get_or_add_rPr().append(ea)
    return box


def rect(slide, x, y, w, h, bg=WHITE, edge=None):
    item = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    item.fill.solid()
    item.fill.fore_color.rgb = color(bg)
    if edge:
        item.line.color.rgb = color(edge)
    else:
        item.line.fill.background()
    item._element.find(qn("p:style")).find(qn("a:effectRef")).set("idx", "0")
    return item


def image(slide, path, x, y, w, h):
    with Image.open(path) as im:
        aspect = im.width / im.height
    draw_w = min(w, h*aspect)
    draw_h = draw_w/aspect
    return slide.shapes.add_picture(str(path), Inches(x+(w-draw_w)/2), Inches(y+(h-draw_h)/2),
                                    Inches(draw_w), Inches(draw_h))


def new_slide(deck, notes):
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color(WHITE)
    slide.notes_slide.notes_text_frame.text = notes
    text(slide, 11.84, 7.03, .68, .23, f"{len(deck.slides):02d}", 11, GRAY, align=PP_ALIGN.RIGHT)
    return slide


def base(deck, section, title, notes):
    slide = new_slide(deck, notes)
    text(slide, .76, .37, 11.8, .27, section, 13, TEAL, bold=True)
    text(slide, .74, .80, 11.87, .75, title, 30, bold=True)
    return slide


def arrow(slide, x, y, down=False):
    shape = MSO_SHAPE.DOWN_ARROW if down else MSO_SHAPE.RIGHT_ARROW
    item = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(.23), Inches(.21))
    item.fill.solid()
    item.fill.fore_color.rgb = color(TEAL)
    item.line.fill.background()
    item._element.find(qn("p:style")).find(qn("a:effectRef")).set("idx", "0")


def flow(slide, labels, y):
    """An editable left-to-right flow with native arrow shapes."""
    widths = (2.02, 2.02, 2.04, 2.04, 2.24)
    x = .76
    for i, (label, width) in enumerate(zip(labels, widths)):
        rect(slide, x, y, width, .66, ICE if i in (0, 4) else CLOUD)
        text(slide, x+.09, y, width-.18, .66, label, 14, bold=True, align=PP_ALIGN.CENTER)
        if i < len(labels)-1:
            arrow(slide, x+width+.07, y+.225)
        x += width+.36


def key(slide, x, y, label, ink, width=1.75):
    rect(slide, x, y+.052, .135, .135, ink)
    text(slide, x+.20, y, width-.20, .24, label, 12, GRAY)


def retrieval_chart(slide, values):
    left, right, top, bottom = 1.33, 8.22, 3.01, 5.97
    for j in range(5):
        level = j/4
        y = bottom - level*(bottom-top)
        rect(slide, left, y, right-left, .010, LINE)
        text(slide, .77, y-.10, .46, .20, f"{level:.0%}", 10.5, GRAY, align=PP_ALIGN.RIGHT)
    colors = (GRAY, TEAL, GOLD)
    for i, (label, ink) in enumerate(zip(("DINOv2", "Mega-T", "Mega-L"), colors)):
        key(slide, 1.37+i*1.54, 2.67, label, ink, 1.49)
    group = (right-left)/3
    for i, (species, scores) in enumerate(zip(("猞猁", "蝾螈", "海龟"), values)):
        center = left+group*(i+.5)
        text(slide, center-.57, bottom+.12, 1.14, .30, species, 14, bold=True, align=PP_ALIGN.CENTER)
        for j, (value, ink) in enumerate(zip(scores, colors)):
            x = center+(j-1)*.64-.245
            h = value*(bottom-top)
            rect(slide, x, bottom-h, .49, h, ink)
            text(slide, x-.125, bottom-h-.28, .74, .23,
                 f"{value:.2%}", 11.5, bold=True, align=PP_ALIGN.CENTER)


def example_images(slide, figures, data, examples, y):
    for i, (heading, case_number, ink) in enumerate(examples):
        x = .76+i*5.99
        text(slide, x, y, 5.75, .41, heading, 20, ink, bold=True)
        rect(slide, x, y+.51, 5.75, 2.45, CLOUD)
        image(slide, figures/f"case_{case_number}.png", x+.05, y+.55, 5.65, 2.37)
        record = data["qualitative"][case_number-1]
        count = record["cached_matches"]
        inliers = record["cached_affine_inliers"]
        text(slide, x, y+3.09, 5.75, .35, f"{count} 个匹配   ·   {inliers} 个仿射内点", 17, ink, bold=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    figures = args.figures
    data = json.loads((figures / "figure_data.json").read_text(encoding="utf-8"))
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(WIDTH), Inches(HEIGHT)
    deck.core_properties.title = "多物种动物个体重识别"
    deck.core_properties.author = ""

    s = new_slide(deck, "给我一张野外拍到的照片，我想回答两个问题：这只动物以前拍到过吗？如果没有，它和今天拍到的哪些照片属于同一只？这是个体识别，下面看看四种动物为什么需要不同的辨识线索。")
    rect(s, .76, .69, .68, .065, TEAL)
    text(s, .76, .91, 11.8, .34, "AnimalCLEF 2026  ·  计算机视觉课程项目", 16, TEAL, bold=True)
    text(s, .71, 1.45, 11.94, .87, "多物种动物个体重识别", 46, bold=True)
    text(s, .76, 2.53, 11.8, .44, "从自然观测照片中找回已知个体，并发现图库之外的新个体。", 20, GRAY)
    image(s, figures/"overview.png", .70, 3.20, 11.92, 2.65)
    rect(s, .76, 6.23, 11.79, .015, LINE)
    text(s, .76, 6.46, 11.79, .35, "姓名 ____________　　学号 ____________　　学校 ____________　　课程 ____________", 15, GRAY)

    s = base(deck, "数据", "四种动物具有不同的个体辨识难点",
             "右边的图用两种方式看样本不均衡。猞猁的照片集中在少数个体，蝾螈则有一半以上的个体只有一张照片，根本凑不出同一只的配对。左右侧或俯仰变化又会遮住斑纹。海龟有较多标注可供检索，角蜥只能依据图像线索发现可能的分组。")
    dataset = data["dataset"]
    totals = (
        (len(dataset), "种动物"),
        (sum(r["train"] for r in dataset), "张有标签照片"),
        (sum(r["identities"] for r in dataset), "个已知个体"),
        (sum(r["test"] for r in dataset), "张官方查询照片"),
    )
    for i, (count, label) in enumerate(totals):
        x = .77+i*3.01
        text(s, x, 1.72, 2.79, .45, f"{count:,}", 26, TEAL, bold=True)
        text(s, x, 2.19, 2.79, .25, label, 13, GRAY)
    rect(s, .76, 2.63, 11.78, .015, LINE)
    species = (
        ("欧亚猞猁", "照片集中在高频个体，左右侧斑纹不同"),
        ("火蝾螈", f'{dataset[1]["singletons"]}/{dataset[1]["identities"]} 个体仅一张标注照片，跨视角可见斑纹变化'),
        ("赤蠵龟", f'{dataset[2]["train"]:,} 张标注照片，依赖头部纹理，预训练数据可能重叠'),
        ("德州角蜥", f'{dataset[3]["test"]} 张查询照片，缺少公开身份标签'),
    )
    for i, (name, observation) in enumerate(species):
        y = 2.91+i*.85
        text(s, .77, y, 5.94, .33, name, 17, bold=True)
        text(s, .77, y+.36, 5.94, .36, observation, 14.5, GRAY)
    rect(s, 6.85, 2.92, .015, 3.69, LINE)
    text(s, 7.15, 2.87, 5.28, .35, "仅一张标注照片的个体占比", 17, bold=True)
    for i, (name, row) in enumerate(zip(("猞猁", "蝾螈", "海龟"), dataset[:3])):
        y = 3.50+i*.46
        share = row["singletons"]/row["identities"]
        text(s, 7.15, y-.11, .67, .31, name, 13)
        rect(s, 7.91, y, 3.59, .14, CLOUD)
        rect(s, 7.91, y, 3.59*share, .14, TEAL if i == 1 else GRAY)
        text(s, 11.58, y-.105, .79, .30, f"{share:.1%}", 13, align=PP_ALIGN.RIGHT)
    top_ten = dataset[0]["top_ten_images"]/dataset[0]["train"]
    text(s, 7.15, 5.12, 5.31, .35, "猞猁标注照片的分布", 17, bold=True)
    rect(s, 7.15, 5.67, 5.22, .26, CLOUD)
    rect(s, 7.15, 5.67, 5.22*top_ten, .26, GOLD)
    text(s, 7.15, 6.02, 5.22, .38, f"照片最多的 10 个个体占 {top_ten:.1%}", 14.5, bold=True)

    s = base(deck, "方法概览", "全局检索与局部验证相结合的个体识别框架",
             "Gallery 是带身份的参考图库，Query 是要辨认的照片。一开始用整张照片筛出可能相关的图对，只有入选的才做局部匹配。图对评分回答两张照片有多像同一只，聚类再综合多张照片的关系，形成个体分组。之后才给分组关联图库身份，或分配新的编号。")
    text(s, .83, 1.76, 11.73, .35, "输入    Gallery 参考图库 + Query 查询照片", 17, bold=True)
    arrow(s, 1.94, 2.28, down=True)
    stages = (
        ("全局检索", "DINOv2 / MegaDescriptor\n余弦相似度 → Top-K 候选"),
        ("局部验证", "ALIKED / DISK\nLightGlue → RANSAC\n只核验候选图对"),
        ("图对评分", "固定权重融合\nLogistic Regression / LightGBM"),
        ("身份聚类", "Average Linkage\nChinese Whispers"),
    )
    for i, (head, detail) in enumerate(stages):
        x = .76+i*3.0
        rect(s, x, 2.72, 2.68, 1.80, ICE if i in (0, 3) else CLOUD)
        text(s, x+.13, 2.92, 2.42, .38, head, 20, bold=True)
        text(s, x+.13, 3.40, 2.42, .95, detail, 13.5, GRAY)
        if i < 3:
            arrow(s, x+2.73, 3.53)
    arrow(s, 10.96, 4.70, down=True)
    text(s, 5.21, 5.08, 7.22, .40, "图库身份锚定 → 已知 Gallery 身份或新个体 ID", 18, TEAL, bold=True, align=PP_ALIGN.RIGHT)
    rect(s, .78, 5.76, 11.76, .015, LINE)
    text(s, .80, 5.91, 11.72, .75,
         "全局特征缩小搜索范围，局部纹理和几何关系补充细节。系统综合两类证据评估图对，\n再把相互支持的照片聚为同一个体。", 16, GRAY)

    s = base(deck, "方法  /  检索", "全局特征提取与候选检索",
             "一张照片被编码成一个向量，也就是 Embedding。余弦相似度比较向量方向，靠前的图对才做局部核验。检索图库时限制每个身份的参考图数，给其他可能的身份留出位置。图里看的是已知身份的第一名是否找对，右下角则单独诊断候选能覆盖多少蝾螈跨视角图对。")
    flow(s, ("动物图片", "DINOv2 / MegaDescriptor", "Embedding", "余弦相似度矩阵", "Top-K 候选"), 1.71)
    text(s, .78, 2.61, .56, .30, "Top-1", 11, bold=True)
    retrieval_chart(s, data["retrieval"])
    text(s, .78, 6.55, 7.48, .31, "已知身份 Query 样本量    猞猁 25 张 / 蝾螈 55 张 / 海龟 329 张", 12.5, GRAY)
    rect(s, 8.43, 2.62, .014, 4.26, LINE)
    text(s, 8.68, 2.60, 3.80, .34, "官方候选策略", 17, bold=True)
    text(s, 8.68, 3.00, 3.87, .87, "猞猁、海龟    Query Top-50\n蝾螈    DINOv2 Top-5 + 跨视角 Top-2\n角蜥    274 张照片两两比较", 12.8)
    text(s, 8.68, 4.00, 3.87, .75, "猞猁和海龟检索图库时，最多覆盖 5 个身份，每个身份最多 2 张参考图。", 12.8, GRAY)
    rect(s, 8.69, 5.02, 3.78, .015, LINE)
    plan = data["salamander_coverage"]["blend_50"]
    hit, total = plan["covered_top_side_positives"], plan["total_top_side_positives"]
    text(s, 8.68, 5.16, 3.81, .43, f"{hit}/{total}（{hit/total:.1%}）", 22, TEAL, bold=True)
    text(s, 8.68, 5.69, 3.84, .89, "蝾螈俯视–侧视正图对的覆盖率\n采用三模型 Top-50 诊断，\n官方候选配置见上方。", 12.8, GRAY)

    s = base(deck, "方法  /  验证", "局部纹理匹配与几何一致性验证",
             "这两组是真实图对。连线把一张图的点连到另一张图，蝾螈主要看黄色斑点，海龟主要看头部纹理。RANSAC 会检验哪些连线能用同一次几何变换解释，符合的叫内点，其余是外点。内点多少、置信度和分布范围会作为下一页的评分依据。")
    text(s, .77, 1.65, 5.76, .34, "匹配", 17, TEAL, bold=True)
    text(s, .77, 2.00, 5.76, .61, "ALIKED / DISK 提取关键点与描述子，\nLightGlue 建立两张照片之间的对应。", 14.5, GRAY)
    text(s, 6.75, 1.65, 5.76, .34, "几何验证", 17, TEAL, bold=True)
    text(s, 6.75, 2.00, 5.76, .61, "RANSAC 区分内点与外点，\n按内点数、置信度和空间覆盖衡量证据。", 14.5, GRAY)
    example_images(s, figures, data, (("蝾螈黄色斑点", 2, NAVY), ("海龟头部纹理", 3, NAVY)), 2.70)
    text(s, .78, 6.39, 11.76, .38, "几何验证可排除不一致的匹配。判断身份仍需结合全局与其他图对证据。", 15.5, GRAY)

    s = base(deck, "方法  /  分组", "综合匹配证据，形成动物个体身份",
             "图对评分把不同类型的证据压成一个分数，说明两张照片有多像同一只。比如猞猁学线性权重，海龟让树模型学习组合，蝾螈更依赖经校准的斑点证据。聚类把多张照片之间的关系综合起来，再根据簇内参考图关联图库。角蜥没有公开身份标签可用来训练监督分类器，所以用固定几何评分做无监督分组。")
    flow(s, ("全局相似度 +\n局部匹配统计", "图对评分", "同一动物的评分", "身份聚类", "图库锚定 / 新身份"), 1.70)
    text(s, .77, 2.57, 6.20, .33, "如何评分", 16, TEAL, bold=True)
    text(s, .77, 2.95, 6.20, .83,
         "Logistic Regression 学习各特征权重\nLightGBM 通过决策树学习特征组合\n固定权重融合对校准后的两类证据加权", 13.6, GRAY)
    text(s, 7.14, 2.57, 5.35, .33, "如何分组", 16, TEAL, bold=True)
    text(s, 7.14, 2.95, 5.36, .68,
         "Average Linkage 根据簇间平均距离合并\nChinese Whispers 沿图中加权连接传播标签", 13.6, GRAY)
    rows = (
        ("物种", "主要身份线索", "图对评分", "聚类"),
        ("猞猁", "DINOv2、Mega-T/L、ALIKED", "多特征 Logistic", "Average Linkage"),
        ("蝾螈", "DINOv2、黄色斑点 ALIKED", "固定权重融合", "Chinese Whispers"),
        ("海龟", "Mega-L、ALIKED、DISK", "LightGBM", "Chinese Whispers"),
        ("角蜥", "ALIKED、几何支持", "固定几何评分", "Average Linkage"),
    )
    for i, row in enumerate(rows):
        y = 4.02+i*.414
        rect(s, .76, y, 11.78, .012, TEAL if i == 0 else LINE)
        for x, width, value in zip((.80, 2.06, 6.85, 9.52), (1.20, 4.61, 2.51, 2.96), row):
            text(s, x, y+.015, width, .382, value, 14, NAVY, bold=i == 0)
    text(s, .78, 6.34, 11.77, .53,
         "蝾螈    0.25 全局 + 0.75 局部       角蜥    无公开身份标签，无法训练监督分类器", 14.5, TEAL, bold=True)

    s = base(deck, "结果  /  独立验证", "独立验证表明，不同物种需要不同的识别策略",
             "这里用独立身份划分的 Confirm 比较两套方案。ARI 衡量我们分出的身份簇跟真实身份有多一致。猞猁和海龟采用表现更好的方案，蝾螈的 LightGBM 在这组数据里得分较低，所以提交仍用固定斑点融合。候选和聚类配置也可能改变，这里比较的是完整方案。")
    key(s, 2.68, 1.76, "固定融合基准 ARI", GRAY, 2.37)
    key(s, 5.00, 1.76, "实验候选 ARI", TEAL, 2.05)
    text(s, 8.92, 1.74, 3.50, .30, "最终决定", 15, bold=True)
    start, span = 2.68, 4.74
    for j in range(5):
        x = start+span*j/4
        rect(s, x, 2.25, .010, 3.57, LINE)
        text(s, x-.22, 5.94, .44, .23, f"{j/4:g}", 10.5, GRAY, align=PP_ALIGN.CENTER)
    decisions = ("采用多特征 Logistic", "保留固定斑点融合", "采用 Mega-L + LightGBM")
    for i, (name, scores, ids, decision) in enumerate(
            zip(("猞猁", "蝾螈", "海龟"), data["confirm"], (11, 117, 87), decisions)):
        y = 2.48+i*1.05
        text(s, .79, y-.09, 1.74, .32, name, 17, bold=True)
        text(s, .79, y+.36, 1.77, .42, f'{scores[0]["images"]:,} 张 Query\n{ids} 个身份', 12, GRAY)
        for j, (score, ink) in enumerate(zip(scores, (GRAY, TEAL))):
            value = score["ari"]
            dy = y+j*.33
            rect(s, start, dy, value*span, .19, ink)
            text(s, start+value*span+.10, dy-.06, .86, .31, f"{value:.5f}", 12, bold=True)
        text(s, 8.92, y+.04, 3.58, .36, decision, 16, bold=True)
        if i == 1:
            text(s, 8.92, y+.40, 3.48, .30, "0.31762 来自测试的 LightGBM", 12.8, GRAY)
    text(s, .79, 6.38, 11.76, .44,
         "ARI 仅针对查询计算，身份数含图库。候选和聚类也可能不同，差值反映整套方案。", 14.4, GRAY)

    private, public = data["score"]["private"], data["score"]["public"]
    s = base(deck, "结果  /  官方测试", f"四物种提交取得 {private} Private ARI",
             "这一页是实际提交在 Kaggle 得到的分数，截图保留了赛后完成的标记。两个分数都是四个物种一起算的。官方没有发布逐物种的测试真值，不能从这个页面拆出每种动物的 ARI，也不能把它当作正式排名。")
    for i, (value, caption, ink) in enumerate(
            ((private, "Private ARI", TEAL), (public, "Public ARI", NAVY), (f'{totals[-1][0]:,}', "张官方查询照片", NAVY))):
        x = .79+i*4.02
        text(s, x, 1.96, 3.64, .87, value, 49, ink, bold=True)
        text(s, x+.03, 2.95, 3.53, .40, caption, 17, GRAY)
    rect(s, .75, 3.88, 11.82, 1.89, CLOUD)
    image(s, figures/"kaggle_actual.png", .93, 4.01, 11.46, 1.63)
    text(s, .80, 6.04, 11.72, .32, "Kaggle 赛后评估 · 四物种汇总", 16, TEAL, bold=True)
    text(s, .80, 6.47, 11.72, .33, "无法计算单物种线上 ARI，赛后结果不代表正式比赛排名。", 15, GRAY)

    s = base(deck, "讨论  /  错误案例", "局部证据不足时，系统仍可能产生错误分组",
             "左边两张照片来自不同的猞猁，最终却进了同一个簇。右边恰好相反，同一只被拆到了两个簇。这些图里有的连线看起来很有说服力，但通过几何检查的并不多。它们是独立验证中的真实案例，用于理解两类错误，错误有多常见要看总体统计。")
    example_images(s, figures, data, (("False Merge  误合并", 5, RED), ("False Split  误拆分", 6, TEAL)), 1.95)
    text(s, .77, 5.49, 5.73, .44, "不同个体被错误归为同一身份。", 16, GRAY)
    text(s, 6.76, 5.49, 5.71, .44, "同一个体被拆分为多个身份。", 16, GRAY)
    text(s, .79, 6.38, 11.74, .42, "真实独立验证案例，用于说明错误类型，无法推断整体错误率。", 15, GRAY)

    s = base(deck, "讨论  /  局限", "当前方法的局限与进一步改进方向",
             "对猞猁，应该增加验证身份数量。蝾螈还需要找回现在遗漏的跨视角图对。对海龟，能追溯预训练数据，或使用独立采集的测试集，才更容易判断泛化。角蜥需要人工抽查或补充标签，这是检验无监督分组准确性的前提。")
    issues = (
        ("猞猁", "独立验证仅 11 个身份，个体样本较少使结果可能波动。"),
        ("蝾螈", "跨视角候选覆盖不足，同一个体可见的斑点区域随视角变化。"),
        ("海龟", "MegaDescriptor 预训练数据存在潜在重叠，缺少逐图训练清单。"),
        ("角蜥", "缺少公开身份真值，无法验证聚类准确率。"),
    )
    for i, (species, issue) in enumerate(issues):
        y = 1.84+i*.84
        rect(s, .77, y, 11.76, .012, LINE)
        text(s, .81, y+.13, 1.10, .54, species, 19, TEAL, bold=True)
        text(s, 2.10, y+.13, 10.32, .54, issue, 17, NAVY)
    rect(s, .76, 5.53, 11.78, 1.18, ICE)
    text(s, 1.01, 5.67, 11.29, .89,
         "全局特征与局部几何证据的结合能改善部分物种的个体识别，\n跨视角泛化、预训练数据独立性和无标签识别准确性仍需进一步研究。", 18, bold=True)

    deck.save(args.output)


if __name__ == "__main__":
    main()
