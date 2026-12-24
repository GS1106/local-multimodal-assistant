"""用语义向量和主题词为 PDF 选择目录，移动时同步更新已有索引。"""
from __future__ import annotations

import os
import re
import shutil
import sqlite3
import stat
import unicodedata
from pathlib import Path

from .documents import read_paper

# 主题别名与检索描述。未知主题直接用用户提供的原文进行语义匹配。
_LEXICON = {
    "CV|Computer Vision|计算机视觉|视觉": (
        "computer vision, image classification, object detection, segmentation, image recognition, "
        "visual features, visual representation, vision transformer, video understanding, 计算机视觉, 图像识别, 目标检测, 图像分割"
    ),
    "NLP|Natural Language Processing|自然语言处理": (
        "natural language processing, text classification, machine translation, language model, "
        "question answering, text generation, word embeddings, natural language understanding, "
        "自然语言处理, 机器翻译, 文本分类, 语言模型"
    ),
    "LLM|LLMs|Large Language Models|大语言模型|大模型": (
        "large language model, LLM, instruction tuning, language modeling, text generation, "
        "language models, reasoning, in-context learning, 大语言模型, 指令微调, 文本生成"
    ),
    "RL|Reinforcement Learning|强化学习": (
        "reinforcement learning, reward, policy optimization, control policy, action space, "
        "agent, policy gradient, actor critic, Q learning, 强化学习, 奖励函数, 策略优化"
    ),
    "Robotics|Robot|Embodied AI|机器人|机器人学|具身智能": (
        "robotics, robot, robotic, manipulation, robot control, vision language action, "
        "navigation, embodied, grasping, robot learning, 机器人, 具身智能, 机械臂, 抓取"
    ),
    "Multimodal|Multimodality|Vision Language|VLM|多模态|图文多模态": (
        "multimodal, multi modal, vision language, image text, visual question answering, "
        "cross modal, image captioning, vision and language, 多模态, 图文匹配, 跨模态, 视觉问答"
    ),
    "Diffusion|Generative|Generative AI|Generation|生成模型|扩散模型|图像生成": (
        "generative model, diffusion, image generation, generative modeling, synthesis, "
        "flow matching, denoising, video generation, generative models, 生成模型, 图像生成, 扩散模型"
    ),
}


def _normalize(text):
    return re.sub(r"[\s_\-‐‑–—]+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


_DESCRIPTIONS = {_normalize(k): v for aliases, v in _LEXICON.items() for k in aliases.split("|")}


def _topics(raw):
    labels = []
    for part in raw.replace("，", ",").split(","):
        label = unicodedata.normalize("NFKC", part.strip())
        # 同时检查 Windows 和 POSIX 规则，禁止路径段、驱动器、设备名及数据流。
        if (not label or label.endswith((".", " ")) or re.search(r'[<>:"/\\|?*\x00-\x1f]', label)
                or re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]|CONIN\$|CONOUT\$",
                                label.split(".")[0].rstrip(), re.I)):
            raise ValueError(f"主题必须是有效的单层文件夹名：{part!r}")
        if label.casefold() not in {x.casefold() for x in labels}:
            labels.append(label)
    return labels


def _excerpt(chunks):
    text = " ".join(" ".join(chunk.split()) for _, chunk in chunks)
    marker = re.search(r"\babstract\b|摘\s*要", text, re.I)
    if marker and marker.start() < 2500:
        text = text[marker.end():].lstrip(" :-—：")
    return text[:1300]


def _coverage(description, title, excerpt):
    """每个不同关键词在标题中出现计 2 分，在摘要中出现计 1 分，上限 4 分。"""
    weight = 0
    for term in description.split(", "):
        term = _normalize(term)
        pattern = (r"(?<![a-z0-9])" + re.escape(term) +
                   (r"s?" if term.isascii() and not term.endswith("s") else "") + r"(?![a-z0-9])")
        weight += 2 * bool(re.search(pattern, title)) + bool(re.search(pattern, excerpt))
        if weight >= 4:
            return 1.0
    return weight / 4


def _classify(rows, labels, encoder):
    descriptions = [_DESCRIPTIONS.get(_normalize(x), x) for x in labels]
    prototypes = encoder.text(descriptions, query=True)
    for start in range(0, len(rows), 16):
        batch = rows[start:start + 16]
        docs = [f"{r['title']}\n{r['_abstract']}" for r in batch]
        cosine = encoder.text(docs, query=False) @ prototypes.T
        for row, sims in zip(batch, cosine):
            title, excerpt = _normalize(row["title"]), _normalize(row.pop("_abstract"))
            scores = [0.93 * float(s) + 0.07 * _coverage(desc, title, excerpt)
                      for s, desc in zip(sims, descriptions)]
            best = max(range(len(labels)), key=scores.__getitem__)
            row.update(topic=labels[best], score=round(scores[best], 6),
                       cosine=round(float(sims[best]), 6))


def _linked(path):
    """Windows 目录联接与普通符号链接都不递归，也不作为目标目录。"""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(info.st_mode) or bool(
        os.name == "nt" and info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _scan(root):
    for folder, dirs, files in os.walk(root):
        base = Path(folder)
        dirs[:] = sorted(d for d in dirs if not _linked(base / d))
        for name in sorted(files):
            path = base / name
            if path.suffix.lower() == ".pdf" and not _linked(path) and path.is_file():
                yield path


def _destination(root, topic, old, reserved):
    folder = root / topic
    if _linked(folder) or folder.resolve().parent != root:
        raise ValueError(f"目标目录不安全：{topic}")
    if folder.exists() and not folder.is_dir():
        raise NotADirectoryError(f"同名文件占用了主题目录：{topic}")
    new = folder / old.name
    if old == new:
        return old
    number = 2
    while new in reserved or os.path.lexists(new):
        new = folder / f"{old.stem} ({number}){old.suffix}"
        number += 1
    reserved.add(new)
    return new


def _place(old, new):
    """同卷优先使用硬链接。跨卷或不支持时，独占创建副本，绝不覆盖已有文件。"""
    try:
        os.link(old, new)
        return
    except FileExistsError:
        raise
    except OSError:
        pass
    with old.open("rb") as source:
        target = new.open("xb")
        try:
            with target:
                shutil.copyfileobj(source, target)
            shutil.copystat(old, new)
        except BaseException:
            new.unlink()
            raise


def _move(old, new, db):
    new.parent.mkdir(exist_ok=True)
    if _linked(old) or _linked(new.parent) or new.parent.resolve().parent != new.parent.parent:
        raise ValueError("源文件或目标目录已改变，停止移动")
    _place(old, new)
    removed = False
    try:
        with db:
            if not db.in_transaction:
                db.execute("BEGIN")
            # files.path 的 ON UPDATE CASCADE 同步更新所有已索引段落。
            db.execute("UPDATE files SET path=? WHERE path=?", (str(new), str(old)))
            old.unlink()
            removed = True
    except BaseException:
        if removed:
            _place(new, old)
        new.unlink()
        raise


def organize(source: Path, topics: str, dry_run: bool, single: bool, encoder, db) -> dict:
    """先完成分类，再执行归档。单篇在原目录下分类，批量在给定根目录下分类。"""
    labels = _topics(topics)
    source = Path(source).expanduser()
    if _linked(source):
        raise ValueError("请选择实际文件或目录，不支持链接")
    source = source.resolve(strict=True)
    if single:
        if not source.is_file() or source.suffix.lower() != ".pdf":
            raise ValueError("请指定单个 PDF 文件")
        root = source.parent
        if root.name.casefold() in {name.casefold() for name in labels}:
            root = root.parent
        paths = [source]
    else:
        if not source.is_dir():
            raise ValueError("批量整理需要指定目录")
        root = source
        paths = list(_scan(root))

    rows, valid = [], []
    for path in paths:
        row = {"source": str(path), "path": str(path)}
        rows.append(row)
        try:
            title, _, chunks = read_paper(path, limit=2)
            abstract = _excerpt(chunks)
            if not abstract:
                raise ValueError("未提取到正文，无法分类")
            row.update(title=title or "", _abstract=abstract)
            valid.append(row)
        except Exception as exc:
            row.update(status="error", error=str(exc))

    if valid:
        _classify(valid, labels, encoder)
    reserved = set(paths)
    for row in valid:
        old = Path(row["source"])
        try:
            new = _destination(root, row["topic"], old, reserved)
            if old == new:
                row["status"] = "unchanged"
            elif dry_run:
                row["status"] = "planned"
            else:
                _move(old, new, db)
                row["status"] = "moved"
            row["path"] = str(new)
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            row.update(status="error", error=str(exc))

    return {"command": "add_paper" if single else "organize_papers",
            "total": len(rows), "dry_run": dry_run, "results": rows}
