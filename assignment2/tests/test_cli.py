"""Offline integration tests for the six commands, using only generated fixtures."""
from __future__ import annotations

from contextlib import closing, redirect_stderr, redirect_stdout
from functools import partial
from io import StringIO
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import pymupdf

# Import this assignment's CLI even when tests run from the combined repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main


class FakeEncoder:
    """One-hot vectors let tests check ranking and routing without model downloads."""

    def __init__(self):
        self.passages = 0
        self.pictures = 0

    def text(self, texts, query=False):
        if not query:
            self.passages += len(texts)
        categories = ("vision", "translation", "reward")
        ids = [next((i for i, word in enumerate(categories) if word in s.lower()), 3)
               for s in texts]
        return np.eye(4, 384, dtype=np.float32)[ids]

    def images(self, images):
        self.pictures += len(images)
        ids = [np.argmax(image.getpixel((0, 0))) for image in images]
        return np.eye(3, 512, dtype=np.float32)[ids]

    def image_query(self, texts):
        ids = [2 if "蓝" in s else 0 for s in texts]
        return np.eye(3, 512, dtype=np.float32)[ids]


class CommandTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name).resolve()
        self.home = root / "state"
        self.library = root / "测试 library"
        self.library.mkdir()
        self.encoder = FakeEncoder()

    def pdf(self, filename, *pages):
        path = self.library / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with pymupdf.open() as doc:
            doc.set_metadata({"title": "Sample paper"})
            for text in pages:
                page = doc.new_page()
                if text:
                    page.insert_text((50, 70), text)
            doc.save(path)
        return path

    def cli(self, *argv, code=0):
        """Exercise parsing, main.execute, display and exit codes together."""
        args = [str(arg) for arg in argv] + ["--home", str(self.home)]
        out, err = StringIO(), StringIO()
        injected = partial(main.execute, encoder=self.encoder)
        with patch.object(main, "execute", injected), redirect_stdout(out), redirect_stderr(err):
            result = main.main(args)
        self.assertEqual(result, code, err.getvalue() + out.getvalue())
        if code == 2:
            self.assertTrue(err.getvalue().strip())
            return None
        if "--json" in args:
            return json.loads(out.getvalue())
        return out.getvalue().splitlines()

    def run_json(self, *args, code=0):
        return self.cli(*args, "--json", code=code)

    def assert_index(self, *expected):
        """Every stored chunk should follow its parent, including after moves."""
        with closing(sqlite3.connect(self.home / "library.sqlite3")) as db:
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
            for table in ("files", "chunks"):
                paths = db.execute(f"SELECT DISTINCT path FROM {table}").fetchall()
                self.assertEqual({Path(row[0]) for row in paths}, set(expected))

    def test_paper_search_page_grouping_and_paths(self):
        primary = self.pdf("sub/策略.pdf", "Introduction.", "Reward improves control.",
                           "Another reward example.")
        other = self.pdf("other.PDF", "Machine translation.")
        self.assertEqual(self.run_json("index_papers", self.library)["total"], 2)
        hits = self.run_json("search_paper", "reward")["results"]
        self.assertEqual([r["path"] for r in hits], [str(primary), str(other)])
        self.assertEqual(hits[0]["page"], 2)
        self.assertIn("Reward improves", hits[0]["snippet"])
        args = ("search_paper", "reward", "--top-k", "1", "--files-only")
        self.assertEqual(self.cli(*args), [str(primary)])
        self.assertEqual(self.run_json(*args), [str(primary)])

    def test_image_search_cache_and_html(self):
        blue = self.library / "sub" / "蓝色.png"
        blue.parent.mkdir()
        Image.new("RGB", (12, 12), "blue").save(blue)
        Image.new("RGB", (12, 12), "red").save(self.library / "a.jpg")
        self.pdf("ignore.pdf", "Paper.")
        self.assertEqual(self.run_json("index_images", self.library)["total"], 2)
        cached = self.run_json("index_images", self.library)["results"]
        self.assertEqual([r["status"] for r in cached], ["cached", "cached"])
        self.assertEqual(self.encoder.pictures, 2)
        preview = self.home / "preview" / "图像.html"
        hit = self.run_json("search_image", "蓝色 <test>", "-k", 1, "--html", preview)
        self.assertEqual(hit["results"][0]["path"], str(blue))
        self.assertEqual(hit["results"][0]["cosine"], 1.0)
        html = preview.read_text(encoding="utf-8")
        self.assertIn("&lt;test&gt;", html)
        self.assertIn("data:image/", html)
        self.assertEqual(self.cli("search_image", "蓝色", "-k", 1, "--files-only"), [str(blue)])

    def test_document_score_breaks_a_tie_between_matching_passages(self):
        short = self.pdf("a.pdf", "Reward signal.", "Machine translation.")
        focused = self.pdf("b.pdf", "Reward signal.", "Reward model.")
        self.run_json("index_papers", self.library)
        paper, incidental = self.run_json("search_paper", "reward")["results"]
        self.assertEqual([paper["path"], incidental["path"]], [str(focused), str(short)])
        self.assertEqual(paper["passage_score"], incidental["passage_score"])
        self.assertGreater(paper["mean_score"], incidental["mean_score"])
        self.assertAlmostEqual(paper["score"],
                               0.6 * paper["passage_score"] + 0.4 * paper["mean_score"])

    def test_changed_deleted_and_cached_papers(self):
        first = self.pdf("one.pdf", "Vision.")
        second = self.pdf("two.pdf", "Reward.")
        self.run_json("index_papers", self.library)
        again = self.run_json("index_papers", self.library)["results"]
        self.assertEqual([r["status"] for r in again], ["cached", "cached"])
        self.assertEqual(self.encoder.passages, 2)
        first.unlink()
        self.pdf("one.pdf", "A study of machine translation across languages.")
        second.unlink()
        self.assertEqual(self.run_json("search_paper", "vision")["results"], [])
        self.assertEqual(self.run_json("index_papers", self.library)["total"], 1)
        self.assertEqual(self.encoder.passages, 3)
        hit = self.run_json("search_paper", "translation")["results"][0]
        self.assertIn("translation", hit["snippet"])
        self.assert_index(first)

    def test_add_paper_dry_run_and_existing_name(self):
        original = self.pdf("paper.pdf", "Computer vision.", "Vision models.")
        occupied = self.pdf("CV/paper.pdf", "Computer vision.")
        old_bytes = occupied.read_bytes()
        self.run_json("index_papers", self.library)
        args = ("add_paper", original, "--topics", "NLP,CV,RL")
        planned = self.run_json(*args, "--dry-run")["results"][0]
        self.assertEqual(planned["status"], "planned")
        self.assertTrue(original.is_file())
        self.assertFalse(Path(planned["path"]).exists())
        self.assert_index(original, occupied)
        moved = self.run_json(*args)["results"][0]
        dest = Path(moved["path"])
        self.assertEqual(moved["status"], "moved")
        self.assertEqual(dest, Path(planned["path"]))
        self.assertEqual(dest.parent, occupied.parent)
        self.assertNotEqual(dest, occupied)
        self.assertEqual(occupied.read_bytes(), old_bytes)
        self.assertFalse(original.exists())
        self.assertTrue(dest.is_file())
        self.assert_index(dest, occupied)
        paths = self.run_json("search_paper", "vision", "--files-only")
        self.assertCountEqual(paths, [str(dest), str(occupied)])

    def test_organize_nested_files_twice(self):
        sources = [self.pdf("a/name.pdf", "Reward signals."),
                   self.pdf("b/name.pdf", "Reward function."),
                   self.pdf("third.pdf", "Machine translation.")]
        self.run_json("index_papers", self.library)
        args = ("organize_papers", self.library, "--topics", "CV，NLP，RL")
        planned = self.run_json(*args, "--dry-run")["results"]
        self.assertEqual(len({r["path"] for r in planned}), 3)
        self.assertTrue(all(p.is_file() for p in sources))
        rows = self.run_json(*args)["results"]
        paths = [Path(r["path"]) for r in rows]
        self.assertCountEqual([p.parent.name for p in paths], ["RL", "RL", "NLP"])
        self.assertTrue(all(p.is_file() for p in paths))
        self.assert_index(*paths)
        repeated = self.run_json(*args)["results"]
        self.assertEqual([r["status"] for r in repeated], ["unchanged"] * 3)
        self.assertTrue(all(r["status"] == "cached" for r in
                            self.run_json("index_papers", self.library)["results"]))

    def test_partial_errors_keep_valid_files(self):
        good = self.pdf("good.pdf", "Vision.")
        blank = self.pdf("empty.pdf", "")
        (self.library / "invalid.jpg").write_bytes(b"invalid")
        result = self.run_json("index_papers", self.library, code=1)
        self.assertCountEqual([r["status"] for r in result["results"]], ["indexed", "error"])
        self.assertEqual(result["total"], 1)
        self.assertEqual(self.run_json("index_images", self.library, code=1)["total"], 0)
        self.assert_index(good)
        self.run_json("add_paper", blank, "--topics", "CV,RL", code=1)
        self.assertTrue(blank.is_file())

    def test_empty_library_invalid_arguments_and_topics(self):
        self.assertEqual(self.run_json("search_image", "蓝色")["results"], [])
        self.cli("search_paper", "  ", code=2)
        self.cli("search_image", "red", "-k", 0, code=2)
        self.cli("index_papers", self.library / "missing", code=2)
        source = self.pdf("safe.pdf", "Vision.")
        self.cli("add_paper", source, "--topics", "CV,RL", "--html", "invalid.txt", code=2)
        self.assertTrue(source.is_file())
        for topic in ("../outside", "NUL", "CV,,NLP"):
            with self.subTest(topic=topic):
                self.cli("add_paper", source, "--topics", topic, code=2)
                self.assertTrue(source.is_file())
        self.assertFalse((self.library.parent / "outside").exists())


if __name__ == "__main__":
    unittest.main()
