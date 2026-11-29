"""Generate local reviews from official image pixels and replayed evidence."""

from html import escape
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageOps

from local_matching import image_variant
from candidate_graph import LYNX, SALAMANDER


CSS = """body{font:15px system-ui,sans-serif;max-width:1160px;margin:30px auto;padding:0 18px;
background:#f4f6f7;color:#182331} h1,h2,h3{line-height:1.2} section,details{background:white;
margin:12px 0;padding:12px;border:1px solid #d6dce1;border-radius:6px} summary{cursor:pointer;font-weight:650}
.row{border-bottom:1px solid #d6dce1;padding:10px 0}.alert{border-left:4px solid #b45a17;padding-left:12px}
.grid{display:flex;gap:10px;flex-wrap:wrap}figure{margin:0}figcaption{font-size:13px;max-width:230px}
figure img{width:180px;height:138px;object-fit:contain;background:#e9edf2}
code{overflow-wrap:anywhere}nav a{display:inline-block;margin:0 12px 4px 0}"""


class Review:
    def __init__(self, target, raw, metadata, side):
        self.target = target
        self.raw = raw
        self.metadata = metadata
        self.side = side
        self.thumbs = target / "thumbs"
        self.thumbs.mkdir()
        self.cache = {}

    def thumbnail(self, image_id, variant="raw"):
        key = str(image_id), variant
        if key in self.cache:
            return self.cache[key]
        row = self.metadata[str(image_id)]
        path = (self.raw / row["path"]).resolve()
        if not path.is_relative_to(self.raw):
            raise ValueError(f"Review image is outside the official image root: {image_id}")
        if variant == "raw":
            with Image.open(path) as decoded:
                image = ImageOps.exif_transpose(decoded).convert("RGB")
            description = "原图"
        else:
            pixels, crop = image_variant(path, variant)
            image = Image.fromarray(pixels)
            description = str(crop[5])
        image.thumbnail((self.side, self.side), Image.Resampling.LANCZOS)
        name = f"{image_id}_{variant}.jpg"
        image.save(self.thumbs / name, quality=84)
        result = self.thumbs / name, description
        self.cache[key] = result
        return result

    def card(self, image_id, variant="raw", role=""):
        row = self.metadata[str(image_id)]
        path, description = self.thumbnail(image_id, variant)
        caption = " · ".join(str(x) for x in (role, image_id, row["orientation"], description) if x != "")
        return (f'<figure><img src="thumbs/{escape(path.name)}" loading="lazy" alt="{escape(caption)}">'
                f'<figcaption>{escape(caption)}</figcaption></figure>')

    def row(self, title, items, flagged=False):
        content = "\n".join(self.card(*item) for item in items)
        style = "row alert" if flagged else "row"
        return f'<div class="{style}"><p>{escape(title)}</p><div class="grid">{content}</div></div>'

    def contact_sheet(self, dataset, examples):
        cell_w, cell_h = 264, 217
        sheet = Image.new("RGB", (2 * cell_w, 45 + len(examples) * cell_h), "#eef2f5")
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 12), f"{dataset}  |  baseline submission visual review", fill="#182331")
        for row, (title, items) in enumerate(examples):
            y = 45 + row * cell_h
            draw.text((12, y), title, fill="#1f2b38")
            for col, (image_id, variant, role) in enumerate(items):
                file, _ = self.thumbnail(image_id, variant)
                with Image.open(file) as image:
                    tile = image.copy()
                tile.thumbnail((246, 175), Image.Resampling.LANCZOS)
                x = col * cell_w
                sheet.paste(tile, (x + (cell_w-tile.width)//2, y+19))
                pose = self.metadata[str(image_id)]["orientation"] or "unspecified"
                draw.text((x+12, y+196), f"{role} {image_id}  {pose}  {variant}", fill="#1f2b38")
        path = self.target / f"visual_{dataset}.jpg"
        sheet.save(path, quality=90)
        return path.name


def write_review(target, raw, metadata, traces, groups, conflicts, lynx, config):
    view = Review(target, raw, metadata, config["thumbnail_side"])
    cv2.setNumThreads(1)
    lines = [
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>AnimalCLEF baseline submission 图像复核</title><style>{CSS}</style></head><body>',
        '<h1>AnimalCLEF 2026 · baseline submission 图像复核</h1>',
        '<p>图像来自本地官方数据。标注为相似度或模型输出。官方 Query 没有公开身份真值。</p>',
        '<nav>' + ''.join(f'<a href="#{escape(dataset)}">{escape(dataset)}</a>' for dataset in groups) + '</nav>',
    ]
    for species, result in groups.items():
        anchors = [row for row in traces if row["dataset"] == species]
        anchors.sort(key=lambda row: (not row["below_cut"], -row["gallery_identities_in_raw_group"],
                                      not row["stronger_gallery_outside_group"], row["affinity"], row["query_id"]))
        examples = []
        lines.append(f'<section id="{escape(species)}"><h2>{escape(species)}</h2>')
        lines.append(f'<p>Query {result["queries"]} · 预测簇 {result["clusters"]} · 单例 {result["singletons"]}'
                     f' · Gallery 锚定 {result["gallery_assigned"]}</p>')
        disagreements = conflicts[species]["raw_groups_with_multiple_gallery_identities"]
        if disagreements:
            lines.append('<details open><summary>同一原始簇内的不同 Gallery 身份</summary>')
            for cluster in disagreements:
                items = [(i, "raw", metadata[str(i)]["identity"] or "Query")
                         for i in [*cluster["references"], *cluster["queries"]]]
                lines.append(view.row(f'原始簇 {cluster["raw_group"]} · {len(cluster["distinct_gallery_identities"])} 个 Gallery 身份',
                                      items, flagged=True))
            lines.append('</details>')
        if anchors:
            lines.append(f'<details><summary>全部 {len(anchors)} 个 Gallery 锚定 Query</summary>')
            for row in anchors:
                flags = []
                if row["below_cut"]:
                    flags.append("直接得分低于聚类阈值")
                if row["gallery_identities_in_raw_group"] > 1:
                    flags.append("原始簇含多个 Gallery 身份")
                if row["stronger_gallery_outside_group"]:
                    flags.append("簇外存在更高分图库图")
                items = [(row["query_id"], "raw", "Query"), (row["gallery_image_id"], "raw", "所选 Gallery")]
                if row["stronger_gallery_outside_group"]:
                    items.append((row["outside_gallery_image_id"], "raw", "簇外 Gallery"))
                labels = " · ".join(flags)
                lines.append(view.row(f'{row["gallery_identity"]} · 得分 {row["affinity"]:.4f} {labels}', items, bool(flags)))
            lines.append('</details>')
            selected = anchors[0]
            examples.append((f"Anchor assignment  score={selected['affinity']:.3f}",
                             [(selected["query_id"], "raw", "Query"), (selected["gallery_image_id"], "raw", "Gallery")]))
        if result["largest_groups"]:
            lines.append('<details open><summary>体量最大的簇</summary>')
            for group in result["largest_groups"]:
                items = [(i, "raw", "Query") for i in group["images"]]
                lines.append(view.row(f'{group["predicted_identity"]} · {len(items)} 张', items))
                if len(items) > 1 and group == result["largest_groups"][0]:
                    examples.append((f"Largest cluster  n={len(items)}", [items[0], items[-1]]))
            lines.append('</details>')
        if species == SALAMANDER:
            lines.append('<details open><summary>黄色 spots 区域与新簇抽查</summary>')
            clusters = [g for g in result["largest_groups"] if "::novel::" in g["predicted_identity"]]
            selected = [g["images"][0] for g in clusters]
            if anchors:
                selected.append(anchors[0]["query_id"])
            for i in dict.fromkeys(selected):
                lines.append(view.row(f'图像 {i} · 原图及 identity benchmark spots 预处理',
                                      [(i, "raw", "Query"), (i, "salamander_spots", "spots")]))
            if selected:
                i = selected[0]
                examples.append(("Original and frozen spots preprocessing",
                                 [(i, "raw", "Query"), (i, "salamander_spots", "Spots")]))
            lines.append('</details>')
        pairs = result["strongest_singleton_neighbor_pairs"]
        lines.append('<details open><summary>单例中最强的邻居配对</summary>')
        for i, row in enumerate(pairs):
            title = f'得分 {row["affinity"]:.4f} · 聚类阈值 {row["threshold"]:.2f}'
            items = [(row["query_id"], "raw", "Singleton"), (row["neighbor_id"], "raw", "Nearest query")]
            lines.append(view.row(title, items, row["affinity"] >= row["threshold"] - 1e-12))
            if not i:
                examples.append((f"Strongest singleton neighbor  score={row['affinity']:.3f}", items))
        lines.append('</details>')
        if species == LYNX:
            lines.append('<details open><summary>有标签 Holdout 的左右跨视角示例</summary>')
            for method, method_stats in lynx.items():
                diagnostics = method_stats["diagnostic"]["examples"]
                for result_name, caption, count in (
                    ("positive_ranked_lower", "正对排在错误首选之后", config["lynx_failed_cross_pairs_per_method"]),
                    ("hit_at_one", "首选命中", 2),
                ):
                    for i, row in enumerate(diagnostics[result_name][:count]):
                        items = [(row["query_image_id"], "raw", "Query"),
                                 (row["top_gallery_image_id"], "raw", "Top-1 Gallery")]
                        lines.append(view.row(f'{method} · {caption} · 正对排名 {row["best_positive_rank"]}', items))
                        if i == 0 and result_name == "positive_ranked_lower":
                            examples.append((f"{method.upper()} labeled cross-view ranking miss", items))
            lines.append('</details>')
        if examples:
            name = view.contact_sheet(species, examples)
            lines.append(f'<p><a href="{escape(name)}">查看精选图像联系表</a></p>')
        lines.append('</section>')
    lines.append('</body></html>')
    (target / "review.html").write_text("\n".join(lines), encoding="utf-8")
