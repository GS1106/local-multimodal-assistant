"""Small, local SQLite index. A file and all its vectors change atomically."""
from pathlib import Path
import sqlite3

import numpy as np

VERSIONS = {"paper": "e5-small-614241f-v1", "image": "clip-b32-3d74acf-58edf8c-v1"}


def connect(home: Path):
    home.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(home / "library.sqlite3", timeout=30)
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS files(
            path TEXT PRIMARY KEY, kind TEXT NOT NULL, version TEXT NOT NULL,
            size INTEGER NOT NULL, modified INTEGER NOT NULL, title TEXT, pages INTEGER
        );
        CREATE TABLE IF NOT EXISTS chunks(
            path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE ON UPDATE CASCADE,
            page INTEGER, body TEXT, vector BLOB NOT NULL
        );
        CREATE INDEX IF NOT EXISTS by_path ON chunks(path);
    """)
    return db


def fingerprint(path):
    st = path.stat()
    return st.st_size, st.st_mtime_ns


def cached(db, path, kind, stamp):
    return db.execute(
        "SELECT pages, title FROM files WHERE path=? AND kind=? AND version=? "
        "AND size=? AND modified=?", (str(path), kind, VERSIONS[kind], *stamp)
    ).fetchone()


def store(db, path, kind, stamp, title, pages, pieces, vectors):
    if stamp != fingerprint(path):
        raise ValueError("文件在建立索引期间发生变化，请重新导入")
    if len(vectors) != len(pieces) or not np.isfinite(vectors).all():
        raise ValueError("向量数量或数值异常")
    with db:
        db.execute("DELETE FROM files WHERE path=?", (str(path),))
        db.execute("INSERT INTO files VALUES(?,?,?,?,?,?,?)",
                   (str(path), kind, VERSIONS[kind], *stamp, title, pages))
        db.executemany("INSERT INTO chunks VALUES(?,?,?,?)", (
            (str(path), page, body, vec.astype("<f4").tobytes())
            for (page, body), vec in zip(pieces, vectors)
        ))


def current_files(db, kind, root=None):
    rows = db.execute("SELECT path,size,modified FROM files WHERE kind=? AND version=?",
                      (kind, VERSIONS[kind])).fetchall()
    active = set()
    for name, size, modified in rows:
        path = Path(name)
        try:
            if fingerprint(path) == (size, modified):
                active.add(name)
        except FileNotFoundError:
            if root is not None and path.is_relative_to(root):
                with db:
                    db.execute("DELETE FROM files WHERE path=?", (name,))
        except OSError:
            continue
    return active
