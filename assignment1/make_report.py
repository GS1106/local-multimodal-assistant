"""Build results/report.html from the reviewed scores and the original ZIP."""

import base64
import argparse
import csv
from collections import Counter, defaultdict
from html import escape
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def changed(r):
    return r["annotation_cls"] != r["final_label"]


def image_uri(archive, filename):
    with archive.open("Experiment1_Image/" + filename) as stream, Image.open(stream) as src:
        image = ImageOps.exif_transpose(src).convert("RGB")
        image.thumbnail((480, 400), Image.Resampling.LANCZOS)
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=85, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def check_groups(rows):
    counts = defaultdict(Counter)
    for row in rows:
        counts[row["filename"].split("_")[0]][row["annotation_cls"]] += 1
    modes = {}
    for key, group in counts.items():
        winners = [c for c, n in group.items() if n == max(group.values())]
        if len(winners) == 1:
            modes[key] = winners[0]
    agree = sum(modes.get(r["filename"].split("_")[0]) == r["final_label"] for r in rows)
    return len(counts), agree


def example(row, heading, images):
    name = escape(row["filename"])
    evidence = escape(row.get("review_note", ""))
    return f"""<article>
        <img alt="{name}" src="{images[row['filename']]}">
        <div><h3>{heading}</h3><code>{name}</code>
        <p>原标注为 <b lang="en">{escape(row['annotation_cls'])}</b>，在 97 个候选类别中排第
        {int(row['original_rank'])}。CLIP 首选 <b lang="en">{escape(row['clip_top1'])}</b>。
        {evidence}</p></div></article>"""


def table_row(row, images):
    name = escape(row["filename"])
    original = float(row["original_score"])
    best = float(row["top1_score"])
    rank = int(row["noise_rank"])
    differs = row["clip_top1"] != row["final_label"]
    note = f"<small>模型首选为 {escape(row['clip_top1'])}</small>" if differs else ""
    return f"""<tr data-review="{int(differs)}">
        <td class="rank">{rank:02d}</td>
        <td class="file"><button type="button" class="zoom" aria-label="放大 {name}">
        <img src="{images[row['filename']]}" alt="{name}"></button>
        <code>{name}</code></td>
        <td class="before" lang="en">{escape(row['annotation_cls'])}</td>
        <td class="after" lang="en">{escape(row['final_label'])}{note}</td>
        <td class="numbers">{original:.4f} → {best:.4f}<small>差值 {best-original:.4f}</small></td>
        </tr>"""


STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f2f5f4;color:#172d31;font:16px/1.65 "Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1140px;margin:auto;background:white;padding:42px clamp(16px,5vw,58px)}
header,footer,.tools,.legend,nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,footer,.legend{justify-content:space-between}
header{border-bottom:2px solid #143d41;padding-bottom:12px;font-weight:700;color:#0d625b;letter-spacing:.05em}
nav{font-size:14px;font-weight:500}
a{color:#12675f;text-decoration:none}
a:hover{text-decoration:underline}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(27px,4vw,40px);line-height:1.32;margin:32px 0 10px;letter-spacing:.01em}
h2{margin:32px 0 10px;font-size:23px}
h3{font-size:16px}
p,footer,.legend,.tools{color:#475d61}
strong,b{color:#18373b}
.summary{font-size:17px;max-width:54em}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;padding:20px 22px;background:#eaf5f1;margin:24px 0}
.metrics strong{display:block;color:#075d56;font-size:34px;font-weight:600;line-height:1.25;font-variant-numeric:tabular-nums}
.metrics span,.legend,article p,footer,.tools{font-size:14px}
.metrics span{display:block;color:#3a565a;margin-top:4px}
.strip{display:flex;height:88px;gap:2px;align-items:flex-end;margin:14px 0 5px;border-bottom:1px solid #bbcaca}
.strip i{flex:1;background:#0e776e;min-height:2px}
.strip i.keep{background:#dfaa72}
.strip i:nth-child(10n){margin-right:4px}
.legend em{font-style:normal;color:#0c655d}
.legend em:last-child{color:#8e501d}
.examples{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:16px 0}
article{display:flex;gap:14px;padding:14px;border:1px solid #dce5e4;align-items:flex-start}
article img{width:30%;height:112px;object-fit:contain;background:#f3f6f5}
article p{line-height:1.55;margin-top:5px}
code{font:12px/1.45 Consolas,monospace;color:#3b5057;overflow-wrap:anywhere}
.note{border-left:3px solid #487e79;padding-left:14px;font-size:14px}
.tools{padding:18px 0}
input,button{font:inherit;accent-color:#12675f}
input[type=search],button{border:1px solid #c1d1cf;padding:6px 12px;background:#fff;color:#173e42;border-radius:5px}
input[type=search]{width:min(100%,320px)}
button{cursor:pointer}
button:hover{background:#eaf5f1}
.tools output{margin-left:auto}
table{width:100%;border-collapse:collapse;table-layout:fixed;font-size:14px;line-height:1.45;overflow-wrap:anywhere}
th,td{text-align:left;padding:10px 8px;border-bottom:1px solid #dae4e3}
th{background:#edf4f2;color:#315654;font-weight:600}
col:nth-child(1){width:7%}col:nth-child(2){width:29%}col:nth-child(3){width:21%}col:nth-child(5){width:18%}
.rank,.numbers{font-variant-numeric:tabular-nums}
.rank{font-weight:600;color:#466265}
.file{display:table-cell}
.file code{display:inline-block;max-width:calc(100% - 95px);vertical-align:middle}
.zoom{width:84px;height:68px;background:#f4f7f6;border:0;padding:0;cursor:zoom-in;vertical-align:middle;margin-right:6px}
.zoom img{width:100%;height:100%;object-fit:contain}
.before,.numbers{color:#52686c}
.after{color:#075e56;font-weight:600}
small{display:block;font-size:12px;font-weight:400;margin-top:3px;color:#855023}
.numbers small{color:#496466}
.batch+.batch thead{display:none}
footer{padding:20px 0 0}
dialog{border:0;border-radius:6px;padding:16px;max-width:94vw}
dialog::backdrop{background:#0f2024ca}
dialog img{display:block;max-width:100%;max-height:65vh;margin:0 auto 12px}
dialog button{margin-left:12px}
[hidden]{display:none!important}
@media screen and (max-width:820px){
 .metrics{grid-template-columns:1fr 1fr}
 .examples{grid-template-columns:1fr}
 .metrics strong{font-size:27px}
 .strip{gap:1px}
 table,tbody,tr,td,td.file{display:block;width:100%}
 thead,colgroup{display:none}
 tr{display:grid;grid-template-columns:36px 1fr;padding:12px 0;border-top:1px solid #a9bfbc}
 td{padding:3px 0;border:none;grid-column:2}
 .rank{grid-column:1;grid-row:1}
 .before:before{content:"原标注　"}
 .after:before{content:"修正为　"}
 .numbers:before{content:"原分 → 最高分　"}
 .numbers small{display:inline;margin-left:10px}
}
@page{size:A4;margin:13mm 13mm 16mm}
@media print{
 *{print-color-adjust:exact;-webkit-print-color-adjust:exact}
 body{font-size:10.5pt;background:#fff}
 main{padding:0;max-width:none}
 nav,.tools,dialog,footer,.interactive{display:none}
 h1{font-size:22pt;margin:6mm 0 2mm}
 h2{font-size:15pt;margin:6mm 0 2mm}
 .summary{font-size:11pt}.metrics{margin:5mm 0;padding:4mm}
 .strip{height:21mm}
 .metrics strong{font-size:22pt}
 .metrics span,.legend,article p,.note{font-size:9pt}
 .examples{grid-template-columns:1fr;margin:3mm 0;gap:2mm}
 article{padding:3mm}article img{width:26mm;height:24mm}article p{margin:0}
 #details,.batch+.batch{break-before:page}
 #details h2{margin-top:0}
 #details>p{font-size:9pt;margin-bottom:3mm}
 .batch+.batch thead{display:table-header-group}
 table{font-size:9pt;line-height:1.25}
 td,th{padding:1.2mm 1mm}
 tr{break-inside:avoid}
 tr[hidden]{display:table-row!important}
 .file code,code{font-size:8pt}
 .file code{display:block;max-width:100%}
 .zoom{width:23mm;height:15mm}
 small{font-size:8pt}
}
"""

SCRIPT = """
const rows = Array.from(document.querySelectorAll("tbody tr"));
const query = document.querySelector("#query"), review = document.querySelector("#review");
function filterRows(){
  const key = query.value.toLowerCase().trim();
  let count = 0;
  for (const row of rows){
    row.hidden = !row.textContent.toLowerCase().includes(key) || (review.checked && row.dataset.review !== "1");
    if (!row.hidden) count++;
  }
  document.querySelector("output").textContent = "显示 " + count + " / " + rows.length + " 条";
}
query.addEventListener("input",filterRows);
review.addEventListener("change",filterRows);
filterRows();
const dialog = document.querySelector("dialog");
document.querySelectorAll(".zoom").forEach(button => button.onclick = () => {
  const source = button.querySelector("img");
  dialog.querySelector("img").src = source.src;
  dialog.querySelector("code").textContent = source.alt;
  dialog.showModal();
});
dialog.onclick = () => dialog.close();
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    with (RESULTS / "all_scores.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["noise_rank"]))
    corrections = [r for r in rows if changed(r)]
    n = len(corrections)
    if n != 50 or len(rows) != 441 or len({r["filename"] for r in rows}) != len(rows):
        raise ValueError("Expected 441 unique images and 50 reviewed corrections")
    classes = len({r["annotation_cls"] for r in rows})
    n_groups, agree = check_groups(rows)
    n_disagree = sum(r["annotation_cls"] != r["clip_top1"] for r in rows)
    matches = sum(r["clip_top1"] == r["final_label"] for r in corrections)
    first, second = rows[n - 1], rows[n]
    n_corrected_classes = len({r["final_label"] for r in corrections})
    with ZipFile(args.data / "Experiment1_Image.zip") as archive:
        images = {r["filename"]: image_uri(archive, r["filename"]) for r in corrections}
        if second and not changed(second):
            images[second["filename"]] = image_uri(archive, second["filename"])
    examples = example(first, f"第 {n} 名　改为 {escape(first['final_label'])}", images)
    examples += example(second, f"第 {n+1} 名　保留原标注", images)
    max_gap = float(rows[0]["gap"])
    strip = "".join(
        f'<i class="{"" if changed(r) else "keep"}" style="height:{100*float(r["gap"])/max_gap:.3f}%" '
        f'title="第 {i} 名 · {escape(r["filename"])} · 差值 {float(r["gap"]):.4f}"></i>'
        for i, r in enumerate(rows[:n_disagree], 1)
    )
    tables = []
    for start in range(0, n, 10):
        body = "".join(table_row(r, images) for r in corrections[start : start + 10])
        tables.append(f"""<div class="batch"><table><colgroup><col><col><col><col><col></colgroup>
            <thead><tr><th>排名</th><th>图片与文件名</th><th>原标注</th><th>修正类别</th>
            <th>原分 → 最高分</th></tr></thead><tbody>{body}</tbody></table></div>""")
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>实验一 · 基于多模态模型的噪声标签检测</title><style>{STYLE}</style></head>
<body><main id="top">
<header>多模态机器学习　/　大作业一<nav><a href="#details">查看修正清单 ↓</a>
<button type="button" onclick="window.print()">打印完整报告</button></nav></header>
<h1>基于多模态模型的噪声标签检测</h1>
<p class="summary">逐一核对 {len(rows)} 张图片与原标注，最终修正 <strong>{n} 条</strong>，
保留 {len(rows)-n} 条。修正类别均沿用数据集中的完整英文名称。</p>
<div class="metrics">
<div><strong>{len(rows)}</strong><span>图片总数</span></div>
<div><strong>{classes}</strong><span>候选类别</span></div>
<div><strong>{n/len(rows):.2%}</strong><span>修正比例</span></div>
<div><strong>{n_corrected_classes}</strong><span>修正后涉及的类别数</span></div></div>
<h2>如何筛查错标图片</h2>
<p>用 OpenAI CLIP ViT-B/32 分别编码全幅缩放图与中心裁剪图，并为每个类别构造 8 条英文提示。
对每个向量做归一化，再分别对两幅视图和同类提示取平均并重新归一化。
计算图像与 {classes} 个类别的余弦相似度，以<strong>最高得分减去原标注得分</strong>衡量错标嫌疑。
模型仅使用图像和类别文本。文件名用于定位图片和复核分组。</p>
<h2>模型排序与图像复核</h2>
<p>模型首选与原标注不同的图片有 {n_disagree} 张。按实验给定的错标数，取差值最大的 {n} 张，采用模型首选类别。
第 {n} 名的差值为 <strong>{float(first["gap"]):.4f}</strong>，第 {n+1} 名降至
<strong>{float(second["gap"]):.4f}</strong>。逐图检查后，保留其余 {n_disagree-n} 张的原标注。</p>
<div class="strip">{strip}</div>
<div class="legend"><span>每根柱表示一张图片的相似度差值，按降序排列</span><span><em>■　修正 {n} 张</em>　　 <em>■　保留 {n_disagree-n} 张</em></span></div>
<div class="examples">{examples}</div>
<p class="note"><strong>交叉核对</strong>　按文件名下划线前的编号分为 {n_groups} 组，将每组出现次数最多的原标注与复核结果比较，
共 {agree} / {len(rows)} 条一致。数据集未提供独立标准答案，以上统计仅衡量不同判断之间的一致性。</p>
<section id="details"><h2>修正清单　·　{n} 张</h2>
<p>排名为全部图片中的可疑程度排名。原分与最高分分别对应原标注和模型首选的余弦相似度。
<span class="interactive">点击图片可放大查看。</span></p>
<div class="tools"><input type="search" id="query" aria-label="检索" placeholder="搜索文件名或英文类别">
<label {('hidden' if matches == n else '')}><input type="checkbox" id="review"> 仅看修正类别与模型首选不同的图片</label>
<output aria-live="polite"></output></div>
{''.join(tables)}</section>
<footer><span>实验一　/　噪声标签检测</span><a href="#top">回到顶部 ↑</a></footer>
</main><dialog><img alt="复核图片"><code></code><button type="button">关闭</button></dialog>
<script>{SCRIPT}</script></body></html>"""
    output = RESULTS / "report.html"
    output.write_text(html, encoding="utf-8")
    print(f"{output} ({n} corrections, {matches} CLIP top-1 matches)")


if __name__ == "__main__":
    main()
