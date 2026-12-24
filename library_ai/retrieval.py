"""Incremental ingestion, bilingual passage ranking and image retrieval."""
from pathlib import Path
import re

import numpy as np

from . import storage
from .documents import IMAGE_SUFFIXES, load_rgb, read_paper


def index(root: Path, kind: str, encoder, db):
    if not root.is_dir():
        raise ValueError(f"找不到目录：{root}")
    suffixes = {".pdf"} if kind == "paper" else IMAGE_SUFFIXES
    paths = sorted(p for p in root.rglob("*") if p.is_file() and
                   not p.is_symlink() and p.suffix.lower() in suffixes)
    results = []
    pending = []

    def flush_images():
        if not pending:
            return
        vectors = encoder.images([item[2] for item in pending])
        for (path, stamp, _, row), vec in zip(pending, vectors, strict=True):
            try:
                storage.store(db, path, kind, stamp, path.name, None, [(None, "")], [vec])
                row["status"] = "indexed"
            except (ValueError, OSError) as exc:
                row.update(status="error", error=str(exc))
        pending.clear()

    for path in paths:
        row = {"path": str(path)}
        results.append(row)
        try:
            stamp = storage.fingerprint(path)
            hit = storage.cached(db, path, kind, stamp)
            if hit:
                row.update(status="cached", pages=hit[0], title=hit[1])
                continue
            if kind == "paper":
                title, pages, pieces = read_paper(path)
            else:
                image = load_rgb(path)
        except Exception as exc:
            row.update(status="error", error=str(exc))
            continue
        if kind == "image":
            pending.append((path, stamp, image, row))
            if len(pending) == 16:
                flush_images()
            continue

        vectors = encoder.text([f"{title}\n{part}" for _, part in pieces])
        try:
            storage.store(db, path, kind, stamp, title, pages, pieces, vectors)
            row.update(status="indexed", pages=pages, title=title, chunks=len(pieces))
        except (ValueError, OSError) as exc:
            row.update(status="error", error=str(exc))
    flush_images()
    return {"command": f"index_{kind}s", "results": results,
            "total": len(storage.current_files(db, kind, root))}


def _terms(query):
    stop = {"what", "are", "how", "has", "the", "for", "and", "was", "with",
            "does", "from", "using", "where", "that", "this", "which", "why"}
    return set(re.findall(r"[a-z][a-z0-9-]{2,}", query.casefold())) - stop


def _excerpts(results, db, encoder, q, terms):
    """Select a supporting sentence from the winning page of each result."""
    candidates = []
    for row in results:
        seen = set()
        for (body,) in db.execute(
                "SELECT body FROM chunks WHERE path=? AND page=? ORDER BY rowid",
                (row["path"], row["page"])):
            if row["page"] == 1:
                body = re.split(r"\bAbstract\b|摘\s*要", body, maxsplit=1, flags=re.I)[-1]
            for sentence in re.split(r"(?<=[.?!])\s+|(?<=[。！？])", body):
                s = sentence.strip()
                if s in seen or len(s) < 12 or "@" in s:
                    continue
                seen.add(s)
                candidates.append((row, s[:300] + ("…" if len(s) > 300 else "")))
        row["_best"] = -float("inf")
    if candidates:
        sim = encoder.text([s for _, s in candidates]) @ q
        for (row, sentence), score in zip(candidates, sim):
            score = float(score) + .018 * len(terms & _terms(sentence)) / max(1, len(terms))
            if score > row["_best"]:
                row.update(_best=score, snippet=sentence)
    for row in results:
        del row["_best"]


def search(query, kind, k, encoder, db):
    query = query.strip()
    if not query or k < 1:
        raise ValueError("查询不能为空，top-k 必须为正整数")
    active = storage.current_files(db, kind)
    payload = {"command": "search_" + kind, "query": query,
               "total": len(active), "results": []}
    if not active:
        return payload
    q = (encoder.text([query], query=True) if kind == "paper"
         else encoder.image_query([query]))[0]
    terms = _terms(query)
    rows = db.execute("""
        SELECT f.path,f.title,c.page,c.body,c.vector FROM files f
        JOIN chunks c ON f.path=c.path WHERE f.kind=? AND f.version=?
        ORDER BY c.rowid
    """, (kind, storage.VERSIONS[kind]))
    best = {}
    totals = {}
    while batch := rows.fetchmany(512):
        matrix = np.stack([np.frombuffer(r[-1], dtype="<f4") for r in batch])
        scores = matrix @ q
        for (name, title, page, body, _), cosine in zip(batch, scores):
            if name not in active:
                continue
            score = float(cosine)
            if kind == "paper":
                # Dense numeric tables rarely supply readable evidence.
                if sum(c.isdigit() for c in body) > len(body) * .30:
                    score -= .06
                # A short literal match helps preserve Latin model names in Chinese queries.
                if terms:
                    hits = terms.intersection(_terms(title + " " + body))
                    score += .018 * len(hits) / len(terms)
                if page == 1:
                    score += .005
                count, total = totals.get(name, (0, 0.0))
                totals[name] = count + 1, total + score
            if name in best and score <= best[name]["score"]:
                continue
            item = {"path": name, "score": score, "cosine": float(cosine)}
            if kind == "paper":
                item.update(title=title, page=page, snippet=body[:250])
            best[name] = item
    # A single incidental mention in a long article should not outrank a paper
    # discussing the query throughout. Keep the best page as the evidence.
    for name, (count, total) in totals.items():
        row = best[name]
        row["passage_score"] = row["score"]
        row["mean_score"] = total / count
        row["score"] = .6 * row["passage_score"] + .4 * row["mean_score"]
    payload["results"] = sorted(best.values(), key=lambda x: (-x["score"], x["path"]))[:k]
    if kind == "paper":
        _excerpts(payload["results"], db, encoder, q, terms)
    return payload
