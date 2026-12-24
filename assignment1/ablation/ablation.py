"""沿用主实验的本地权重与数据，比较两种图像视图设置和两种提示模板设置。"""
import os
import sys
import io
import csv
import json
import argparse
from pathlib import Path
from zipfile import ZipFile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("HF_HOME", str(BASE / "models" / "hf_cache"))
import detect as d
import numpy as np
import torch
from torch.nn.functional import normalize
from PIL import Image, ImageOps


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=BASE / "data")
    ap.add_argument("--out", type=Path, default=BASE / "output" / "ablation")
    ap.add_argument("--reference", type=Path, default=BASE / "results" / "noisy_labels.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    device = args.device
    torch.manual_seed(0)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    print("device", torch.cuda.get_device_name() if device == "cuda" else device)
    rows, labels, archive = d.load_data(args.data)
    d.prepare_model()
    model = d.CLIPModel.from_pretrained(d.MODEL_DIR, local_files_only=True, weights_only=True).eval().to(device)
    tok = d.CLIPTokenizerFast.from_pretrained(d.MODEL_DIR, local_files_only=True)
    proc = d.CLIPImageProcessor.from_pretrained(d.MODEL_DIR, local_files_only=True)
    text8 = d.text_vectors(model, tok, labels, device)
    # 使用与主实验完全相同的类别映射，只保留首条提示。
    template = d.TEMPLATES[0]
    names = [s.split(",")[0] for s in labels]
    batch = tok([template.format(d.NAMES.get(s, s)) for s in names],
                padding=True, return_tensors="pt").to(device)
    text1 = normalize(model.get_text_features(**batch).float(), dim=-1)
    accum = {key: [] for key in ("center_1", "center_8", "both_1", "both_8")}
    with ZipFile(archive) as z:
        for start in range(0, len(rows), 16):
            images = []
            for row in rows[start:start + 16]:
                with Image.open(io.BytesIO(z.read("Experiment1_Image/" + row["filename"]))) as im:
                    images.append(ImageOps.exif_transpose(im).convert("RGB"))
            crop = proc(images=images, return_tensors="pt").pixel_values
            scaled = [im.resize((224, 224), Image.Resampling.BICUBIC) for im in images]
            full = proc(images=scaled, do_resize=False, do_center_crop=False,
                        return_tensors="pt").pixel_values
            pixels = torch.cat((crop, full)).to(device)
            feats = model.get_image_features(pixel_values=pixels).float()
            a, b = normalize(feats, dim=-1).chunk(2)
            for view, vectors in (("center", a), ("both", normalize(a + b, dim=-1))):
                for number, text in ((1, text1), (8, text8)):
                    accum[f"{view}_{number}"].append((vectors @ text.T).cpu().numpy())
            print(start + len(images), "/", len(rows))
    matrices = {k: np.concatenate(parts) for k, parts in accum.items()}
    comparisons = {k: d.rank_predictions(rows, labels, s) for k, s in matrices.items()}
    # 所有预测完成后，再将各变体与本次提交结果相对照。
    source = json.loads(args.reference.read_text(encoding="utf-8-sig"))
    ref = {r["filename"]: r["true_label"] for r in source}
    assert len(source) == len(ref) == 50
    baseline = np.load(BASE / "results/similarities.npz")
    filenames = [r["filename"] for r in rows]
    assert labels == baseline["labels"].tolist() and filenames == baseline["filenames"].tolist()
    delta = np.max(np.abs(baseline["scores"] - matrices["both_8"]))
    print("max abs. difference for both_8", float(delta))
    assert delta < 1e-5
    np.savez_compressed(args.out / "ablation_scores.npz", filenames=filenames, labels=labels, **matrices)
    summaries = []
    for key, predictions in comparisons.items():
        assert np.isfinite(matrices[key]).all() and matrices[key].shape == (441, 97)
        ordered = sorted(predictions, key=lambda r: r["noise_rank"])
        save_csv(args.out / (key + ".csv"), ordered)
        top = ordered[:50]
        ranks = [r["original_rank"] for r in top]
        summary = dict(
            method=key, top1_disagrees=sum(r["original_rank"] > 1 for r in ordered),
            in_submission=sum(r["filename"] in ref for r in top),
            same_correction=sum(ref.get(r["filename"]) == r["clip_top1"] for r in top),
            original_rank_min=min(ranks), original_rank_median=float(np.median(ranks)),
            original_rank_mean=float(np.mean(ranks)), original_rank_max=max(ranks),
            gap_50=top[-1]["gap"], gap_51=ordered[50]["gap"],
            separation=round(top[-1]["gap"] - ordered[50]["gap"], 8))
        print(summary)
        summaries.append(summary)
        for r in ordered:
            f = r["filename"]
            if (f in ref) != (r["noise_rank"] <= 50) or (f in ref and ref[f] != r["clip_top1"]):
                print("difference", key, f, r["noise_rank"], r["clip_top1"], ref.get(f))
    save_csv(args.out / "ablation_summary.csv", summaries)


if __name__ == "__main__":
    main()
