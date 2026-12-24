"""Extract page-aware PDF passages and load oriented RGB images."""
from pathlib import Path
import re
import unicodedata

import pymupdf
from PIL import Image, ImageOps

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif", ".gif"}


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\x00", "")
    text = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", text)
    return " ".join(text.split())


def _title(page, meta: str, fallback: str) -> str:
    if meta and 4 < len(meta) <= 240 and not re.search(
            r"untitled|microsoft word|\.docx?$|\.tex$|^arxiv:|^\$", meta, re.I):
        return clean(meta)
    # Many arXiv PDFs omit metadata. Prefer large type near the top of page 1.
    lines = []
    data = page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    for block in data["blocks"]:
        for line in block.get("lines", []):
            if line["bbox"][1] > page.rect.height * 0.48 or line["dir"][0] < .9:
                continue
            spans = line["spans"]
            s = clean("".join(span["text"] for span in spans))
            if len(s) >= 3 and not re.match(r"arxiv:|https?://", s, re.I):
                size = max(span["size"] for span in spans)
                lines.append((size, line["bbox"][1], s))
    if not lines:
        return fallback
    peak = max(line[0] for line in lines)
    top = min(y for size, y, _ in lines if size >= peak * .93)
    title = " ".join(s for size, y, s in lines
                     if size >= peak * .90 and top - 2 <= y <= top + peak * 3)
    return (title[:220] or fallback).strip()


def passages(text: str):
    """Keep sentences together when possible, with a short overlap."""
    start = 0
    while start < len(text):
        # Most Latin text fits more characters per 512 tokens than Chinese.
        chunk = text[start:start + 1300]
        width = 410 if len(re.findall(r"[\u3400-\u9fff]", chunk)) > 150 else 1300
        end = min(len(text), start + width)
        if end < len(text):
            tail = text[start + width * 2 // 3:end]
            boundary = max(tail.rfind(sep) for sep in (". ", "。", "！", "？", "\n"))
            if boundary == -1:
                boundary = tail.rfind(" ")
            if boundary >= 0:
                end = end - len(tail) + boundary + 1
        yield text[start:end].strip()
        if end == len(text):
            break
        start = end - width // 10
        gap = text.find(" ", start, start + 20)
        if gap >= 0:
            start = gap + 1


def read_paper(path: Path, limit: int | None = None):
    """Return title, original page count and (1-based page, passage) pairs."""
    with pymupdf.open(path) as doc:
        if not doc.is_pdf or doc.needs_pass or not len(doc):
            raise ValueError("文件不是有效 PDF、受密码保护或无页面")
        title = _title(doc[0], doc.metadata.get("title", ""), path.stem)
        count = len(doc)
        rows = []
        for i in range(min(limit, count) if limit else count):
            text = clean(doc[i].get_text("text"))
            rows.extend((i + 1, part) for part in passages(text) if part)
        if not rows:
            raise ValueError("页面没有可提取的文字，请先进行 OCR")
    return title, count, rows


def load_rgb(path: Path):
    with Image.open(path) as pic:
        return ImageOps.exif_transpose(pic).convert("RGB")
