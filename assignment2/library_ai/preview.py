"""Self-contained HTML snapshots for the six local-library commands."""
from __future__ import annotations

import base64
import io
import math
from collections import Counter
from html import escape
from pathlib import Path

from PIL import Image, ImageOps

TITLES = {
    "search_paper": "文献语义检索",
    "search_image": "以文搜图",
    "organize_papers": "批量整理论文",
    "add_paper": "单篇论文归档",
    "index_papers": "论文索引",
    "index_images": "图像索引",
}
STATUS = {
    "moved": "已移动", "planned": "待移动", "unchanged": "未变动", "error": "失败",
    "indexed": "已索引", "cached": "复用索引", "skipped": "已跳过", "added": "已添加",
    "updated": "已更新", "copied": "已复制", "failed": "失败", "missing": "文件缺失",
    "archived": "已归档", "reused": "复用索引", "new": "新增", "ok": "成功",
}


def _name(value):
    """Show the last component only, including for snapshots made on another OS."""
    return str(value or "").replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def _count(value):
    try:
        return f"{int(value):,}" if value is not None and int(value) >= 0 else ""
    except (TypeError, ValueError, OverflowError):
        return ""


def _score(row, label="相似度"):
    try:
        score = float(row.get("score"))
    except (ValueError, TypeError):
        return ""
    if not math.isfinite(score):
        return ""
    return f'<span class="score"><span>{label}</span> <b>{score:.4f}</b></span>'


def _image(row, rank):
    name = escape(_name(row.get("path")))
    try:
        with Image.open(row["path"]) as source:
            image = ImageOps.exif_transpose(source)
            image.thumbnail((1080, 900), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            image.convert("RGB").save(buf, "JPEG", quality=88, optimize=True)
        uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        photo = f'<img src="{uri}" alt="{name}">'
    except (OSError, ValueError, KeyError, TypeError, Image.DecompressionBombError):
        photo = "<span>无法读取缩略图</span>"
    return f"""<figure><div class="photo">{photo}<b class="badge">{rank:02d}</b></div>
      <figcaption><code>{name}</code>{_score(row)}</figcaption></figure>"""


def _gallery(rows):
    # First five matches share the same canvas. Keep each image's full field of view.
    group = "gallery lead" if len(rows) >= 5 else "gallery"
    cards = [_image(row, n) for n, row in enumerate(rows, 1)]
    html = f'<section class="{group}">{"".join(cards[:5])}</section>'
    if len(rows) > 5:
        html += f'<section class="gallery">{"".join(cards[5:])}</section>'
    return html


def _paper(row, rank):
    name = _name(row.get("path"))
    title = str(row.get("title") or name)
    if title == str(row.get("path")):
        title = name
    page = _count(row.get("page"))
    locator = f'<b>第 {page} 页</b>' if page else ""
    filename = f"<code>{escape(name)}</code>" if name and name != title else ""
    snippet = " ".join(str(row.get("snippet") or "").split())
    if len(snippet) > 275:
        brief = snippet[:275].rsplit(" ", 1)[0] if " " in snippet[205:275] else snippet[:275]
        body = f"""<details><summary><span>{escape(brief)}…</span></summary>
        <p>{escape(snippet)}</p></details>"""
    else:
        body = f"<p>{escape(snippet)}</p>" if snippet else ""
    return f"""<article><span class="rank">{rank:02d}</span>
      <div class="paper"><h2>{escape(title)}</h2><div class="locator">{locator}{filename}</div>
      {body}</div>{_score(row, "排序分")}</article>"""


def _status(row):
    slug = row.get("status", "")
    css = "bad" if slug in ("failed", "error", "missing") else "state"
    return f'<span class="{css}">{STATUS.get(slug, "—")}</span>'


def _file_row(row, archive, show_pages):
    name = _name(row.get("path") or row.get("source"))
    old = _name(row.get("source"))
    caption = str(row.get("title") or "")
    if caption in (name, str(row.get("path") or ""), str(row.get("source") or "")):
        caption = ""
    filename = f'<code>{escape(name)}</code>'
    if old and name and old != name:
        filename = f'<code>{escape(old)} → {escape(name)}</code>'
    cells = f'<td><strong>{escape(caption)}</strong>{filename}</td>'
    if archive:
        topic = escape(_name(row.get("topic")))
        cells += f'<td class="topic">{topic or "—"}</td><td>{_score(row, "") or "—"}</td>'
    elif show_pages:
        cells += f'<td>{_count(row.get("pages")) or "—"}</td>'
    return f'<tr>{cells}<td>{_status(row)}</td></tr>'


def _files(rows, archive):
    pages = not archive and any(row.get("pages") is not None for row in rows)
    topics = Counter(_name(row.get("topic")) for row in rows if row.get("topic"))
    overview = ""
    if archive and topics:
        bars = "".join(
            f'<li><span>{escape(topic)}</span><b>{count}</b></li>'
            for topic, count in topics.items()
        )
        overview = f'<aside><h2>分类目录</h2><ul>{bars}</ul></aside>'
    elif not archive:
        counts = Counter(STATUS.get(row.get("status")) for row in rows)
        summary = "".join(
            f'<span>{status} <b>{count}</b></span>' for status, count in counts.items() if status
        )
        if summary:
            overview = f'<div class="stats">{summary}</div>'
    extra = "<th>主题文件夹</th><th>得分</th>" if archive else ("<th>页数</th>" if pages else "")
    entries = "".join(_file_row(row, archive, pages) for row in rows)
    cls = "with-tree" if archive and topics else ""
    return f"""<section class="{cls}">{overview}<div class="table"><table><thead>
    <tr><th>文件</th>{extra}<th>状态</th></tr></thead><tbody>{entries}</tbody>
    </table></div></section>"""


STYLE = """
*{box-sizing:border-box}
:root{--ink:#142f36;--accent:#006858;--quiet:#50676b;--rule:#d8e2df;--pale:#e6f3ee}
body{margin:0;color:var(--ink);background:#fafbf9;font:16px/1.5 "Segoe UI","Microsoft YaHei",sans-serif}
h1,h2,p,figure,ul{margin:0}h1,h2,p,strong,code,li{overflow-wrap:anywhere}
.wrap{width:min(1152px,91%);margin:auto}
header{background:#123c40;color:#fff}
header .wrap,.intro,figcaption,.locator,.stats,li{display:flex;align-items:center;gap:14px}
header .wrap{min-height:61px;gap:12px}
.brand{font-size:21px;font-weight:650;letter-spacing:-.5px}
.mark{width:22px;height:21px;border:solid #8fdcca;border-width:0 5px;position:relative;transform:skew(-9deg)}
.mark:after{content:"";position:absolute;inset:4px 4px 0;background:#8fdcca}
header code{color:#c3e6e1;margin-left:auto;font-size:14px}
code,.rank,.badge,.score b{font-family:Consolas,"Liberation Mono",monospace}
code{color:var(--quiet);font-size:14px}
.intro,figcaption,li{justify-content:space-between}
.intro{padding:27px 0 23px;align-items:flex-end}
.kind{font-size:14px;font-weight:bold;color:var(--accent);letter-spacing:.11em;margin:0 0 6px}
h1{font-size:clamp(25px,2.5vw,34px);line-height:1.3;letter-spacing:-.02em}
h2{font-size:21px;line-height:1.3}
.info{display:flex;align-items:center;gap:20px;color:var(--quiet);font-size:15px;white-space:nowrap}
.info b,.stats b{font-size:21px;color:var(--ink);font-variant-numeric:tabular-nums}
main{padding-bottom:45px}
article,.table,aside,figure{background:white;border:1px solid var(--rule);border-radius:11px}
article{display:grid;grid-template-columns:45px 1fr auto;gap:14px;padding:19px 23px;margin-bottom:13px}
.rank{font-size:21px;font-weight:bold;color:var(--accent);line-height:1.3}
.paper{min-width:0}.locator{margin:8px 0;gap:10px;flex-wrap:wrap}
.locator b{color:var(--accent);font-size:13px;background:var(--pale);border-radius:4px;padding:2px 9px}
article p,summary{color:#354d53;font-size:16px;line-height:1.55}
summary{list-style:none;cursor:pointer}
summary::-webkit-details-marker{display:none}
summary:after{content:"展开片段";color:var(--accent);font-size:14px;font-weight:600;white-space:nowrap;margin-left:6px}
details[open] summary span{display:none}details[open] summary:after{content:"收起片段";margin-left:0}
.score{color:var(--quiet);font-size:13px;white-space:nowrap}
.score b{font-size:16px;color:var(--accent);font-weight:600}
article .score{text-align:right;line-height:1.2}article .score b{display:block;font-size:22px;margin-top:4px}
.gallery{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:15px;margin-bottom:15px}
.gallery.lead{grid-template-columns:repeat(4,minmax(0,1fr));grid-auto-rows:264px}
figure{overflow:hidden;display:flex;flex-direction:column}
.lead figure:first-child{grid-column:span 2;grid-row:span 2}
.photo{height:256px;display:grid;place-items:center;background:#eaf0ee;position:relative;color:var(--quiet)}
.lead .photo{height:auto;flex:1;min-height:0}
.photo img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}
.badge{position:absolute;top:10px;left:10px;min-width:32px;text-align:center;border-radius:5px;
  font-size:15px;background:#112f37df;color:white;padding:3px 6px}
figcaption{font-size:14px;padding:11px 12px;gap:5px;flex-wrap:wrap}
figcaption code{font-size:13px;color:var(--ink)}
.lead figure:first-child figcaption{padding:14px 16px}
.lead figure:first-child code,.lead figure:first-child .score b{font-size:17px}
.with-tree{display:grid;grid-template-columns:222px minmax(0,1fr);gap:18px;align-items:start}
aside{padding:17px}aside h2{font-size:17px;margin:0 0 9px}ul{padding:0}
li{padding:11px 0;border-bottom:1px solid var(--rule);gap:5px}li:last-child{border:0}
li span{display:flex;align-items:center;gap:10px;min-width:0}
li span:before{content:"";width:17px;height:12px;border-radius:2px;background:#2d887a;
  flex-shrink:0;box-shadow:-4px -4px 0 -2px #72b4a8}
li b{font-variant-numeric:tabular-nums;color:var(--accent)}
.stats{gap:30px;padding:0 0 15px;color:var(--quiet)}
.table{overflow:auto}
table{border-spacing:0;width:100%;text-align:left}
th,td{padding:12px 17px;border-bottom:1px solid var(--rule)}
th{background:#edf3f1;color:#3c5459;font-size:14px;font-weight:600;white-space:nowrap}
td{font-size:15px;font-variant-numeric:tabular-nums}
td:not(:first-child){width:1%;white-space:nowrap}
td.topic{font-weight:600;color:var(--accent);white-space:normal;overflow-wrap:anywhere;min-width:106px}
td strong{display:block;line-height:1.35}td strong:not(:empty){margin-bottom:4px}
tr:last-child td{border:0}
.bad{color:#ac351d}.state{color:var(--accent)}
.empty{border-block:1px solid var(--rule);padding:36px 0;color:var(--quiet)}
@media(max-width:1010px){
 .gallery,.gallery.lead{grid-template-columns:repeat(2,minmax(0,1fr))}
 .with-tree{grid-template-columns:1fr}ul{display:flex;gap:10px 23px;flex-wrap:wrap}li{border:0}
}
@media(max-width:720px){
 .intro{align-items:flex-start;flex-direction:column}
 .brand{font-size:17px}header code{font-size:12px}
 article{display:flex;flex-wrap:wrap;padding:16px;gap:8px}
 article .score{margin-left:auto}article .score b{display:inline;font-size:18px}
 .paper{order:3;width:100%}.paper h2{font-size:18px}
 .gallery,.gallery.lead{grid-template-columns:1fr;grid-auto-rows:auto}
 .lead figure:first-child{grid-column:auto;grid-row:auto}
 .lead .photo{flex:none;height:260px}
 .stats{flex-wrap:wrap;gap:10px}
 th,td{padding:10px}.table table{min-width:460px}
}
@media print{body{background:white}article,figure,tr{break-inside:avoid}
 *{print-color-adjust:exact;-webkit-print-color-adjust:exact}summary:after{display:none}}
"""


def write_preview(payload: dict, path: Path) -> None:
    """Export a snapshot, not a live connection to the user's files or database."""
    command = str(payload.get("command") or "")
    rows = [row if isinstance(row, dict) else {"path": row}
            for row in (payload.get("results") or [])]
    title = TITLES.get(command, "运行结果")
    query = str(payload.get("query") or "").strip()
    archive = command in {"organize_papers", "add_paper"}
    searching = command in {"search_paper", "search_image"}
    label = "图像" if command in {"index_images", "search_image"} else "论文"
    heading = f'<p class="kind">{title}</p><h1>{escape(query)}</h1>' if query else f"<h1>{title}</h1>"
    total = _count(payload.get("total"))
    info = ""
    if searching and total:
        info += f"<span>{label}库 <b>{total}</b> {'张' if label == '图像' else '篇'}</span>"
    if archive and payload.get("dry_run"):
        info += "<span>预览模式，未移动文件</span>"
    info += f"<span>{'返回' if searching else '本次记录'} <b>{len(rows)}</b> 条</span>"
    if not rows:
        body = '<p class="empty">没有可展示的记录</p>'
    elif command == "search_image":
        body = _gallery(rows)
    elif command == "search_paper":
        body = "".join(_paper(row, n) for n, row in enumerate(rows, 1))
    else:
        body = _files(rows, archive)

    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>{title} — Local Library</title><style>{STYLE}</style></head>
<body><header><div class="wrap"><span class="mark" aria-hidden="true"></span>
<span class="brand">Local Library</span><code>{escape(command)}</code></div></header>
<main class="wrap"><div class="intro"><div>{heading}</div><div class="info">{info}</div></div>
{body}</main></body></html>"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
