"""按 CLIP 相似度差值导出两列清单，再记录图像复核说明及分组一致性。"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(rows):
    # 只在确定 final_label 后进行。本步骤不会改变图片排名、入选名单或类别。
    groups = defaultdict(Counter)
    for r in rows:
        groups[r["filename"].split("_", 1)[0]][r["annotation_cls"]] += 1
    mode = {}
    for key, counts in groups.items():
        top = counts.most_common(2)
        if len(top) == 1 or top[0][1] > top[1][1]:
            mode[key] = top[0][0]
    diff = [r["filename"] for r in rows
            if mode.get(r["filename"].split("_", 1)[0]) != r["final_label"]]
    return {"groups": len(groups), "unique_modes": len(mode),
            "distinct_modal_labels": len(set(mode.values())),
            "agreements": len(rows) - len(diff), "disagreements": diff}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    out = args.out
    with (out / "clip_predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with (ROOT / "review.csv").open(encoding="utf-8-sig", newline="") as f:
        changes = list(csv.DictReader(f))
    reviewed = {item["filename"]: item for item in changes}
    names = {r["filename"] for r in rows}
    labels = {r["annotation_cls"] for r in rows}
    if (len(rows) != 441 or len(names) != 441 or len(labels) != 97 or
            sorted(int(r["noise_rank"]) for r in rows) != list(range(1, 442))):
        raise ValueError("输入的预测表不符合实验数据规模或排名不完整。")
    if len(reviewed) != len(changes) or not reviewed.keys() <= names:
        raise ValueError("复核表中存在重复文件或未知文件。")
    submission = []
    for r in rows:
        name = r["filename"]
        original = r["annotation_cls"]
        # 名单与修正类别全部来自模型。复核表只补充图像观察，不参与预测。
        final = r["clip_top1"] if int(r["noise_rank"]) <= 50 else original
        if final not in labels:
            raise ValueError(f"预测类别不在原词表内 {name} {final}")
        r["final_label"] = final
        r["review_note"] = reviewed.get(name, {}).get("reason", "")
        if final != original:
            submission.append({"filename": name, "true_label": final})
    if len(submission) != 50:
        raise ValueError(f"复核后得到 {len(submission)} 条，请检查模型版本及候选排名是否改变。")
    write_csv(out / "all_scores.csv", rows)
    write_csv(out / "noisy_labels.csv", submission)
    (out / "noisy_labels.json").write_text(
        json.dumps(submission, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    corrected = [r for r in rows if r["annotation_cls"] != r["final_label"]]
    stats = {
        "images": len(rows), "classes": len(labels),
        "clip_disagrees_with_original": sum(r["original_rank"] != "1" for r in rows),
        "corrections": len(submission),
        "distinct_corrected_classes": len({r["final_label"] for r in corrected}),
        "min_gap_selected": min(float(r["gap"]) for r in corrected),
        "max_gap_unselected": max(float(r["gap"]) for r in rows if int(r["noise_rank"]) > 50),
        "cross_check_only": audit(rows),
    }
    summary = json.dumps(stats, ensure_ascii=False, indent=2)
    (out / "summary.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
