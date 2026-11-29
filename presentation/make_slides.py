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
WHITE, CLOUD, ICE, WARM, LINE = "FFFFFF", "F2F5FA", "E5F5F2", "FCF3E4", "D9E2ED"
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


def new_slide(deck, notes, background=WHITE):
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color(background)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def base(deck, section, title, notes):
    slide = new_slide(deck, notes)
    text(slide, .76, .38, 11.8, .28, section, 13, TEAL, bold=True)
    text(slide, .74, .82, 11.9, .75, title, 32, bold=True)
    return slide


def table(slide, widths, rows, *, x=.75, y=1.92, height=.65, size=16):
    for index, row in enumerate(rows):
        at = x
        bg = NAVY if index == 0 else (WHITE if index % 2 == 0 else CLOUD)
        rect(slide, x, y, sum(widths), height, bg)
        for col, (value, width) in enumerate(zip(row, widths)):
            text(slide, at+.15, y, width-.30, height, str(value), size, WHITE if not index else NAVY,
                 bold=index == 0 or col == 0,
                 align=PP_ALIGN.LEFT if col < 2 else PP_ALIGN.CENTER)
            at += width
        y += height


def callout(slide, message, y=6.31, bg=ICE):
    rect(slide, .75, y, 11.83, .62, bg)
    text(slide, .99, y, 11.36, .62, message, 16, bold=True)


def group_bars(slide, xywh, values, categories, legends, colors):
    """Editable data bars, labels, legend and grid."""
    x,y,w,h = xywh
    left=x+.66
    across=w-.90
    top=y+.42
    baseline=y+h-.51
    scale=baseline-top
    for j in range(5):
        val=j/4
        yy=baseline-val*scale
        rect(slide,left,yy,across,.011,LINE)
        text(slide,x,yy-.10,.52,.21,f"{val:.0%}",10,GRAY,align=PP_ALIGN.RIGHT)
    step=across/len(categories)
    bw=step*.66/len(legends)
    for i, (cat, group) in enumerate(zip(categories, values)):
        center=left+step*(i+.5)
        text(slide,center-step*.49,baseline+.12,step*.98,.29,cat,12,GRAY,align=PP_ALIGN.CENTER)
        for j,(val,ink) in enumerate(zip(group,colors)):
            bx=center+(j-len(legends)/2)*bw
            by=baseline-val*scale
            rect(slide,bx,by,bw*.9,val*scale,ink)
            text(slide,bx-.18,by-.27,bw*.9+.36,.23,f"{val:.1%}",11,NAVY,bold=True,align=PP_ALIGN.CENTER)
    for j, (label, ink) in enumerate(zip(legends,colors)):
        xx=left+j*min(2.02,across/len(legends))
        rect(slide,xx,y+.02,.17,.17,ink)
        text(slide,xx+.24,y-.04,1.77,.29,label,11,GRAY)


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
    species = ("欧亚猞猁", "火蝾螈", "赤蠵龟", "德州角蜥")

    s = new_slide(deck, "介绍课程项目的研究问题。拿到一张动物照片，既可能要找回图库中已登记的个体，也可能要和其他观测一起识别为新个体。下面按数据、方法、结果和风险展开。")
    rect(s, .76, .69, .68, .065, TEAL)
    text(s, .76, .91, 11.8, .34, "AnimalCLEF 2026  ·  计算机视觉课程项目", 16, TEAL, bold=True)
    text(s, .71, 1.45, 11.94, .87, "多物种动物个体重识别", 46, bold=True)
    text(s, .76, 2.53, 11.8, .44, "从自然观测照片中找回已知个体，并发现图库之外的新个体", 20, GRAY)
    image(s, figures/"overview.png", .70, 3.20, 11.92, 2.65)
    rect(s, .76, 6.23, 11.79, .015, LINE)
    text(s, .76, 6.46, 11.79, .35, "姓名 ____________　　学号 ____________　　学校 ____________　　课程 ____________", 15, GRAY)

    s = base(deck, "数据分析", "四种动物，三种有标注图库",
             "图片数来自官方 metadata.csv。三种动物提供已登记个体的照片，查询可以对应已知或新个体。角蜥没有公开个体标签或参考图库，只能在查询中发现个体簇。")
    rows = [("物种", "有标签照片", "有标签个体", "官方查询照片")]
    rows.extend((name, f'{r["train"]:,}', f'{r["identities"]:,}', f'{r["test"]:,}')
                for name, r in zip(species, data["dataset"]))
    rows.append(("合计", "13,074", "1,102", "2,409"))
    table(s, (2.78, 2.95, 2.95, 3.15), rows, height=.59, size=18)
    callout(s, "任务输出   每张查询图像对应一个已知或新发现的个体身份", 5.96)

    s = base(deck, "数据分析", "蝾螈个体的重复观测最少",
             "以身份为统计单位。蝾螈 587 个个体中 310 个只有一张标注照片，无法组成自己的正样本图对。猞猁的另一种不均衡是少数高频个体，照片最多的 10 个个体占 58.7%。误拆分和误合并的计数也会受到个体观测频率影响。")
    text(s, .76, 1.87, 7.25, .39, "仅有一张照片的个体占比", 20, bold=True)
    for i, (name, row) in enumerate(zip(species, data["dataset"][:3])):
        y = 2.80+i*.88
        rate = row["singletons"]/row["identities"]
        text(s, .78, y-.15, 1.56, .45, name, 16, bold=True)
        rect(s, 2.39, y, 4.02, .19, CLOUD)
        rect(s, 2.39, y, (rate/.60)*4.02, .19, TEAL if i == 1 else GRAY)
        text(s, 6.58, y-.15, 1.33, .46, f"{rate:.1%}", 19, bold=True)
    rect(s, 8.30, 2.50, .021, 3.04, LINE)
    text(s, 8.64, 2.58, 3.88, .57, "17 / 1 / 13", 37, TEAL, bold=True)
    text(s, 8.67, 3.36, 3.87, .87, "猞猁、蝾螈和海龟\n每个个体的照片数中位数", 16, GRAY)
    text(s, 8.67, 4.58, 3.87, .65, "猞猁照片最多的 10 个个体\n占全部标注照片的 58.7%", 15, GRAY)
    callout(s, "310 个蝾螈个体只有一张标注照片，无法提供同个体配对", 6.19)

    s = base(deck, "数据分析", "俯视与侧视的同个体配对很难进入候选",
             "用 265 张蝾螈校准照片构成 34980 个无序图对，其中 390 对同身份，179 对为俯视与侧视。用三个全局编码器合成的 Top-50 候选图，候选选入 14 个跨视角正对。真实身份只用于事后统计候选覆盖率。这是独立的覆盖诊断，实际提交使用 DINOv2 和专门的跨视角候选。")
    plan = data["salamander_coverage"]["blend_50"]
    covered, total = plan["covered_top_side_positives"], plan["total_top_side_positives"]
    text(s, .77, 2.03, 6.3, .95, f"{covered} / {total}", 59, TEAL, bold=True)
    text(s, .83, 3.15, 5.62, .80, "被 Top-50 候选覆盖的\n同个体俯视–侧视图对", 21, bold=True)
    rect(s, 7.14, 2.10, 5.20, .52, CLOUD)
    rect(s, 7.14, 2.10, 5.20*covered/total, .52, TEAL)
    text(s, 7.14, 2.92, 5.26, .68, f"覆盖率 {covered/total:.1%}   ·   诊断样本 265 张", 19, bold=True)
    text(s, 7.18, 4.07, 5.21, 1.17, "官方蝾螈查询中有 391 张俯视、\n298 张侧视。不同视角显示的\n斑点区域可能只有部分重叠。", 17, GRAY)
    callout(s, "局部匹配只能核验被选中的图对，候选召回形成第一道瓶颈。", 6.20)

    s = base(deck, "方法", "全局缩小搜索范围，局部核验纹理",
             "DINOv2 和 MegaDescriptor 比较整张图的表征，决定哪些图对值得进一步处理。ALIKED 或 DISK 找局部关键点，LightGlue 匹配并通过几何模型检验。把全局相似度、局部证据和缺失标记用于配对，按物种分群并关联图库。未计算和计算后零匹配作为不同状态输入。")
    stages = [
        ("全局检索", "DINOv2 / MegaDescriptor\n按余弦相似度选候选"),
        ("局部核验", "ALIKED / DISK + LightGlue\n统计对应点、内点和覆盖率"),
        ("配对评分", "固定融合 / Logistic / LightGBM\n结合分数和证据可用性"),
        ("身份分簇", "Average / Chinese Whispers\n簇内关联图库身份"),
    ]
    for i, (head, body) in enumerate(stages):
        x = .75+i*3.01
        rect(s, x, 2.22, 2.80, 2.25, ICE if i in (0, 1) else CLOUD)
        text(s, x+.16, 2.50, 2.49, .41, head, 22, bold=True)
        text(s, x+.16, 3.11, 2.51, .78, body, 12.6, GRAY)
        if i < 3:
            text(s, x+2.80, 3.12, .22, .38, "›", 16, TEAL, bold=True, align=PP_ALIGN.CENTER)
    text(s, .78, 5.05, 11.60, .45, "区分局部证据状态", 19, bold=True)
    text(s, .78, 5.68, 11.60, .45, "未计算    /    已计算但零匹配    /    有匹配但未通过几何验证    /    有几何支持", 17, GRAY)

    s = base(deck, "方法", "不同物种使用不同的身份线索",
             "猞猁用多维 Logistic 融合三个编码器与 ALIKED。蝾螈的全局输入用原图，局部对黄色斑点区域提取 ALIKED 并按固定权重融合。海龟的检索使用三个全局编码器，LightGBM 评分只使用 Mega-L 的全局分数和两种局部证据。角蜥对全部 37401 对图像比较，用固定几何规则。")
    table(s, (1.86, 5.17, 2.25, 2.55), [
        ("物种", "配对依据", "评分", "聚类"),
        ("猞猁", "DINOv2、Mega-T/L + ALIKED", "Logistic", "Average"),
        ("蝾螈", "DINOv2 + 黄色斑点 ALIKED", "固定权重", "Chinese Whispers"),
        ("海龟", "Mega-L + ALIKED、DISK", "LightGBM", "Chinese Whispers"),
        ("角蜥", "ALIKED 对全部 37,401 对图像做核验", "置信度 × 内点支持", "Average"),
    ], y=2.02, height=.70, size=15)
    text(s, .80, 6.08, 11.75, .66, "有图库参考的簇按簇内最强参考关联身份；无参考的簇分配新身份。", 18, GRAY)

    s = base(deck, "方法与实例", "局部匹配利用可重复出现的空间图案",
             "左图是遮罩后的蝾螈黄色斑点，右图是海龟头部纹理。连线为真实 LightGlue 匹配，数字来自完整对应点统计。仿射内点由同一个局部几何变换解释。在另一组蝾螈验证中，原图和斑点 ALIKED 方案的 ARI 分别是 0.4249 和 0.5105；校准和几何配置也有变化，不能把差值只归因于裁剪。")
    for i, (head, case) in enumerate((("蝾螈  ·  黄色斑点", 2), ("海龟  ·  头部纹理", 3))):
        x = .76+i*6.02
        text(s, x, 1.96, 5.77, .42, head, 22, bold=True)
        rect(s, x, 2.58, 5.77, 2.54, CLOUD)
        image(s, figures/f"case_{case}.png", x+.05, 2.62, 5.67, 2.46)
        example = data["qualitative"][case-1]
        text(s, x, 5.29, 5.77, .45,
             f'{example["cached_matches"]} 个匹配点对   ·   {example["cached_affine_inliers"]} 个仿射内点',
             17, TEAL, bold=True)
    text(s, .77, 6.40, 11.8, .35, "连线展示部分实际匹配。内点表示满足局部几何一致性的对应关系。", 14, GRAY)

    s = base(deck, "结果  /  检索", "Mega-L 擅长检索猞猁和海龟",
             "在每个物种内，三个编码器使用完全相同的已知图库和查询。样本数分别是 25、55 和 329 张。这里衡量首个结果是否同身份，只反映已知身份检索。蝾螈三个编码器都低，因此用斑点图案提供额外证据。海龟结果要结合预训练重叠风险阅读。")
    group_bars(s, (.76, 1.93, 9.38, 4.57), data["retrieval"],
               ("猞猁", "蝾螈", "海龟"), ("DINOv2", "Mega-T", "Mega-L"),
               (GRAY, TEAL, GOLD))
    rect(s, 10.38, 2.61, .021, 2.64, LINE)
    text(s, 10.71, 2.68, 1.79, .88, "14.5%", 31, TEAL, bold=True)
    text(s, 10.73, 3.72, 1.83, 1.00, "蝾螈的最高\n已知身份 Top-1", 15, GRAY)
    text(s, .79, 6.69, 11.72, .32, "已知身份 Top-1  ·  猞猁 25 张，蝾螈 55 张，海龟 329 张", 14, GRAY)

    s = base(deck, "结果  /  聚类", "多特征评分在猞猁和海龟验证集上表现更好",
             "Fit 估计参数，Calib 选配置，Confirm 在冻结后只评一次。表中两种配方按相同的物种内 Query 和图库划分比较，固定融合也只用 Fit 拟合。猞猁和海龟的粒度按最终选定的方法展示。两种配方可能同时改变评分或候选，无法把差值归于一个分类器。蝾螈 LightGBM 精确率更高但召回率降低，提交使用固定斑点融合。")
    table(s, (1.45, 3.90, 1.78, 1.90, 2.80), [
        ("物种", "多特征评分方案", "固定融合 ARI", "多特征 ARI", "查询 / 个体"),
        ("猞猁", "Logistic 与全局、局部特征", f'{data["confirm"][0][0]["ari"]:.5f}',
         f'{data["confirm"][0][1]["ari"]:.5f}', "135 张 / 11 个体"),
        ("蝾螈", "LightGBM 与斑点特征", f'{data["confirm"][1][0]["ari"]:.5f}',
         f'{data["confirm"][1][1]["ari"]:.5f}', "259 张 / 117 个体"),
        ("海龟", "LightGBM 与 Mega-L、局部特征", f'{data["confirm"][2][0]["ari"]:.5f}',
         f'{data["confirm"][2][1]["ari"]:.5f}', "1,715 张 / 87 个体"),
    ], y=2.06, height=.69, size=14.5)
    text(s, .79, 5.20, 11.75, .48, "蝾螈采用固定斑点融合。验证中的 LightGBM 漏掉更多同个体图对。", 17, TEAL, bold=True)
    text(s, .79, 6.13, 11.77, .75, "ARI 衡量身份分簇与标注的一致性。个体数含图库，指标仅基于查询。", 15, GRAY)

    s = base(deck, "结果  /  官方测试", "四物种提交的 Private ARI 为 0.57086",
             "截图原样来自 Kaggle。提交包含四种动物的 2409 张官方查询。Public 为 0.51987，Private 为 0.57086，均是总体得分。显示赛后评分，不代表比赛排名。官方测试身份未公开，无法把总分分解为单物种 ARI。")
    vals = [(f'{float(data["score"]["private"]):.5f}', "Private ARI", TEAL),
            (f'{float(data["score"]["public"]):.5f}', "Public ARI", NAVY),
            ("2,409", "官方查询照片", NAVY)]
    for i, (value, caption, color_value) in enumerate(vals):
        x = .78+i*4.04
        text(s, x, 2.00, 3.56, .83, value, 50, color_value, bold=True)
        text(s, x+.05, 2.96, 3.32, .39, caption, 17, GRAY)
    rect(s, .74, 4.02, 11.86, 1.81, CLOUD)
    image(s, figures/"kaggle_actual.png", .96, 4.14, 11.42, 1.56)
    text(s, .78, 6.21, 11.76, .47, "Kaggle 赛后评分   ·   四物种汇总   ·   官方测试未发布单物种 ARI", 16, GRAY)

    s = base(deck, "误差分析", "图对证据弱时，猞猁可能误合并或误拆分",
             "左图是两个不同个体进入同一预测簇，展示的图对只有 5 个仿射内点，不能据此确认为单一致因。右图是同一个体被拆到不同簇，只有一对点匹配且无仿射支持。这两张是真实的独立验证样例，用来说明误差类型，不能推断频率。")
    for i, (head, case, detail) in enumerate([
        ("误合并", 5, "不同个体被归为一簇，31 个匹配中有 5 个内点。"),
        ("误拆分", 6, "同一个体被拆到不同簇，仅有 1 个匹配，无内点。"),
    ]):
        x = .76+i*5.99
        text(s, x, 2.06, 5.81, .45, head, 22, RED if not i else TEAL, bold=True)
        rect(s, x, 2.70, 5.76, 2.55, CLOUD)
        image(s, figures/f"case_{case}.png", x+.07, 2.77, 5.62, 2.41)
        text(s, x, 5.49, 5.68, .81, detail, 16, GRAY)
    text(s, .77, 6.57, 11.81, .34, "示例来自有标签的独立验证集，供核查误差类型。", 13.5, GRAY)

    s = base(deck, "局限与风险", "这些结果适用于当前数据和评估范围",
             "海龟预训练数据集与竞赛海龟数据有已知来源重叠，权重缺少逐图清单，无法划清模型见过哪些照片。猞猁验证 11 个个体，样本波动会影响结论。蝾螈面临候选覆盖和样本不足。角蜥无公开标签，因此只报告 216 个预测簇。结束时总结结合全局和局部对部分物种有用，可靠泛化仍需更多跨视角的独立数据。")
    risks = (
        ("猞猁", "独立验证仅 11 个个体。少数高频个体可能较大幅度影响结果。"),
        ("蝾螈", "俯视–侧视候选覆盖不足，斑点几何证据难以到达被遗漏的图对。"),
        ("海龟", "MegaDescriptor 预训练数据存在重叠风险，缺少逐图训练清单。"),
        ("角蜥", f'无公开身份真值。{data["official_clusters"]["TexasHornedLizards"]} 个预测簇只能描述输出结构。'),
    )
    table(s, (2.06, 9.77), [("物种", "解读结果时应考虑"), *risks], y=1.98, height=.70, size=17)
    callout(s, "进一步检验泛化性能需要有身份标签、覆盖多视角且独立采集的数据。", 6.22)

    deck.save(args.output)


if __name__ == "__main__":
    main()
