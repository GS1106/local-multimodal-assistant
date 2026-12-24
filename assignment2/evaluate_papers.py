"""Compare best-passage and combined rankings on eight example questions.

Only the evaluation harness reads arXiv identifiers. Neither indexing nor
searching uses the expected answers. Filenames should include the arXiv ID.
"""
import argparse
import csv
import os
from contextlib import closing
from pathlib import Path

from library_ai.encoders import Encoders
from library_ai.retrieval import search
from library_ai.storage import connect, current_files

QUESTIONS = (
    ("Transformer 的核心架构是什么？", "1706.03762"),
    ("卷积网络如何通过残差连接训练更深的网络？", "1512.03385"),
    ("BERT 如何进行双向语言模型预训练？", "1810.04805"),
    ("怎样让智能体用深度强化学习玩 Atari 游戏？", "1312.5602"),
    ("PPO 如何限制策略更新幅度？", "1707.06347"),
    ("用自然语言监督进行图像分类的 CLIP 模型", "2103.00020"),
    ("OpenVLA 如何实现机器人操作？", "2406.09246"),
    ("变分自编码器与重参数化技巧", "1312.6114"),
)


def evaluate(home, output):
    rows = []
    encoder = Encoders(home)
    with closing(connect(home)) as db:
        files = current_files(db, "paper")
        for query, target in QUESTIONS:
            if not any(target in Path(p).stem for p in files):
                raise ValueError(f"论文库中未找到文件名含 {target} 的论文")
            ranking = search(query, "paper", len(files), encoder, db)["results"]
            baseline = sorted(ranking, key=lambda r: (-r["passage_score"], r["path"]))

            def rank(items):
                return next(i for i, item in enumerate(items, 1)
                            if target in Path(item["path"]).stem)

            rows.append([query, target, rank(baseline), rank(ranking),
                         Path(baseline[0]["path"]).name, Path(ranking[0]["path"]).name])
    with output.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["问题", "目标 arXiv ID", "最高段落分排名", "综合分排名", "原首位", "综合首位"])
        writer.writerows(rows)
    for col, title in [(2, "最高段落分"), (3, "综合分")]:
        counts = [sum(r[col] <= k for r in rows) for k in (1, 3)]
        print(f"{title}  首位 {counts[0]}/{len(rows)}，前三 {counts[1]}/{len(rows)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=os.getenv("LIBRARY_AI_HOME") or
                        Path(__file__).resolve().parent / ".library")
    parser.add_argument("--output", type=Path, default=Path("paper_metrics.csv"))
    args = parser.parse_args()
    evaluate(args.home, args.output)
