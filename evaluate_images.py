"""Evaluate Chinese category retrieval using the original COCO128 YOLO labels."""
import argparse
import csv
import os
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from library_ai.encoders import Encoders
from library_ai.storage import connect, current_files, VERSIONS

# Names in the contiguous YOLO class order, not the sparse COCO category IDs.
NAMES = (
    "人 自行车 汽车 摩托车 飞机 公交车 火车 卡车 船 交通灯 消防栓 停车标志 停车计时器 长椅 "
    "鸟 猫 狗 马 绵羊 牛 大象 熊 斑马 长颈鹿 背包 雨伞 手提包 领带 行李箱 飞盘 滑雪板 单板滑雪板 "
    "运动用球 风筝 棒球棒 棒球手套 滑板 冲浪板 网球拍 瓶子 葡萄酒杯 杯子 叉子 刀 勺子 碗 "
    "香蕉 苹果 三明治 橙子 西兰花 胡萝卜 热狗 披萨 甜甜圈 蛋糕 椅子 沙发 盆栽 床 餐桌 马桶 "
    "电视 笔记本电脑 鼠标 遥控器 键盘 手机 微波炉 烤箱 烤面包机 水槽 冰箱 书 时钟 花瓶 "
    "剪刀 泰迪熊 吹风机 牙刷"
).split()


def evaluate(archive, home, output):
    with ZipFile(archive) as z:
        images = {Path(f).stem for f in z.namelist()
                  if "/images/train2017/" in f and f.endswith(".jpg")}
        labels = {
            Path(file).stem: {int(line.split()[0]) for line in z.read(file).decode().splitlines()
                              if line.strip()}
            for file in z.namelist() if "/labels/train2017/" in file and file.endswith(".txt")
        }
    paired = images.intersection(labels)
    if len(images) != 128 or not paired:
        raise ValueError("请指定包含原图和 YOLO 标注的 COCO128 压缩包")
    with closing(connect(home)) as db:
        active = current_files(db, "image")
        items = [(Path(p).stem, np.frombuffer(vec, dtype="<f4")) for p, vec in db.execute(
            "SELECT path,vector FROM chunks JOIN files USING(path) "
            "WHERE kind='image' AND version=? ORDER BY path", (VERSIONS["image"],)
        ) if p in active and Path(p).stem in images]
    if len(items) != len(images) or {s for s, _ in items} != images:
        raise ValueError("请先完整索引 COCO128 原图，确保每个文件名只出现一次")
    print(f"原图 {len(images)}，图像与标注配对 {len(paired)}，未配对图像 {sorted(images-paired)}")
    items = [item for item in items if item[0] in paired]
    ids, vectors = zip(*items)
    counts = [sum(i in labels[key] for key in paired) for i in range(len(NAMES))]
    selected = [i for i, n in enumerate(counts) if n >= 5]
    queries = [f"一张包含{NAMES[i]}的照片" for i in selected]
    scores = Encoders(home).image_query(queries) @ np.stack(vectors).T
    rows = []
    for i, query, score in zip(selected, queries, scores):
        names = [ids[j] for j in np.argsort(-score, kind="stable")[:5]]
        hits = [int(i in labels[n]) for n in names]
        rows.append([i, NAMES[i], query, counts[i], hits[0], sum(hits), sum(hits)/5, *names])
    with output.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["id", "class", "query", "positive", "hit@1", "hits@5", "P@5",
                         "rank1", "rank2", "rank3", "rank4", "rank5"])
        writer.writerows(rows)
    print(f"类别 {len(rows)}，首位命中 {sum(r[4] for r in rows)}/{len(rows)}，"
          f"前五命中 {sum(r[5] for r in rows)}/{5*len(rows)}，"
          f"平均 P@5 = {np.mean([r[6] for r in rows]):.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="原始 coco128.zip")
    parser.add_argument("--home", type=Path, default=os.getenv("LIBRARY_AI_HOME") or
                        Path(__file__).resolve().parent / ".library")
    parser.add_argument("--output", type=Path, default=Path("metrics.csv"))
    args = parser.parse_args()
    evaluate(args.archive, args.home, args.output)
