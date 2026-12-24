"""实验一，CLIP 全量推理。模型只接收图片像素与候选类文本。"""
import argparse
import csv
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

REPO = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
WEIGHT_SHA256 = "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f"
MODEL_DIR = Path(os.environ.get("CLIP_MODEL_DIR", ROOT / "models" / "clip-vit-base-patch32"))
TEMPLATES = (
    "a photo of a {}.",
    "a close-up photo of the {}.",
    "a photo of the {}.",
    "a photo of a small {}.",
    "a photo of a large {}.",
    "a cropped photo of a {}.",
    "a bright photo of the {}.",
    "a photo of one {}.",
)
# 使用含义明确的英语名称，减少 organ、switch 等多义词的歧义。输出仍保留原词表。
NAMES = {
    "amphibian": "amphibious vehicle",
    "scale": "weighing scale",
    "organ": "pipe organ",
    "notebook": "notebook computer",
    "clumber": "Clumber spaniel dog",
    "Madagascar cat": "ring-tailed lemur",
    "switch": "electrical switch",
    "king snake": "kingsnake",
    "Angora": "Angora rabbit",
    "black widow": "black widow spider",
    "Newfoundland": "Newfoundland dog",
    "patas": "patas monkey",
    "chow": "chow chow dog",
    "English springer": "English springer spaniel dog",
    "collie": "collie dog",
    "Blenheim spaniel": "Blenheim spaniel dog",
    "sax": "saxophone",
    "pickup": "pickup truck",
    "chiton": "chiton mollusk",
    "bolete": "bolete mushroom",
    "harvestman": "harvestman with long legs",
    "shoji": "Japanese shoji sliding screen",
    "tub": "large tub or vat",
    "consomme": "consomme soup",
    "swing": "playground swing",
    "breastplate": "armored breastplate",
    "vestment": "ceremonial church vestment",
    "studio couch": "studio couch or day bed",
    "dock": "boat dock",
    "apiary": "apiary with beehives",
    "diaper": "baby diaper",
    "disk brake": "disc brake",
    "car mirror": "car rear view mirror",
    "siamang": "siamang gibbon",
    "slug": "garden slug",
    "jacamar": "jacamar bird",
    "ptarmigan": "ptarmigan bird",
}


def prepare_model():
    required = ["config.json", "tokenizer.json", "tokenizer_config.json",
                "special_tokens_map.json", "preprocessor_config.json",
                "vocab.json", "merges.txt", "pytorch_model.bin"]
    if any(not (MODEL_DIR / f).is_file() for f in required):
        from huggingface_hub import snapshot_download
        snapshot_download(REPO, revision=REVISION, local_dir=MODEL_DIR,
                          allow_patterns=required, token=False, max_workers=4)
    h = hashlib.sha256()
    with (MODEL_DIR / "pytorch_model.bin").open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != WEIGHT_SHA256:
        raise ValueError("模型权重 SHA-256 不匹配，请检查下载。")
    print("CLIP weight SHA-256 verified", flush=True)


def load_data(data):
    rows = json.loads((data / "experiment_1_infos.json").read_text(encoding="utf-8-sig"))
    labels = sorted({r["annotation_cls"] for r in rows})
    names = [r["filename"] for r in rows]
    archive = data / "Experiment1_Image.zip"
    with zipfile.ZipFile(archive) as z:
        members = [n for n in z.namelist() if n.startswith("Experiment1_Image/")
                   and n.lower().endswith((".jpg", ".jpeg", ".png"))]
    if len(rows) != 441 or len(set(names)) != len(rows) or len(labels) != 97:
        raise ValueError("标注数、唯一文件名数或类别数与实验不符。")
    if sorted(members) != sorted("Experiment1_Image/" + n for n in names):
        raise ValueError("压缩包与标注文件不匹配。")
    return rows, labels, archive


def text_vectors(model, tokenizer, labels, device):
    texts = []
    for label in labels:
        short = label.split(",")[0]
        # 各类模板数量相同，每种提示先单独归一化，再按类平均。
        texts.extend(t.format(NAMES.get(short, short)) for t in TEMPLATES)
    vectors = []
    for i in range(0, len(texts), 128):
        ids = tokenizer(texts[i:i + 128], padding=True, return_tensors="pt").to(device)
        vectors.append(F.normalize(model.get_text_features(**ids).float(), dim=-1))
    v = torch.cat(vectors).reshape(len(labels), len(TEMPLATES), -1)
    return F.normalize(v.mean(1), dim=-1)


def image_vectors(model, processor, images, device):
    # 中心裁剪保留物体的比例，全幅缩放保留图像边缘。
    cropped = processor(images=images, return_tensors="pt").pixel_values
    full = [im.resize((224, 224), Image.Resampling.BICUBIC) for im in images]
    whole = processor(images=full, do_resize=False, do_center_crop=False,
                      return_tensors="pt").pixel_values
    pixels = torch.cat((cropped, whole)).to(device)
    features = model.get_image_features(pixel_values=pixels).float()
    a, b = F.normalize(features, dim=-1).chunk(2)
    return F.normalize(a + b, dim=-1)


def rank_predictions(rows, labels, scores):
    results = []
    for row, sim in zip(rows, scores):
        order = np.argsort(-sim, kind="stable")
        original = labels.index(row["annotation_cls"])
        best = order[0]
        results.append(dict(
            filename=row["filename"], annotation_cls=row["annotation_cls"],
            clip_top1=labels[best], original_score=round(float(sim[original]), 8),
            top1_score=round(float(sim[best]), 8),
            original_rank=order.tolist().index(original) + 1,
            gap=round(float(sim[best] - sim[original]), 8),
            clip_top2=labels[order[1]], clip_top3=labels[order[2]]))
    for k, row in enumerate(sorted(results, key=lambda r: -r["gap"]), 1):
        row["noise_rank"] = k
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    torch.manual_seed(0)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    rows, labels, archive = load_data(args.data)
    info = torch.cuda.get_device_name() if args.device.startswith("cuda") else "CPU"
    print(f"PID {os.getpid()} | {info} | {len(rows)} images | {len(labels)} classes", flush=True)
    prepare_model()
    model = CLIPModel.from_pretrained(MODEL_DIR, local_files_only=True,
                                      weights_only=True).eval().to(args.device)
    tokenizer = CLIPTokenizerFast.from_pretrained(MODEL_DIR, local_files_only=True)
    processor = CLIPImageProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    text = text_vectors(model, tokenizer, labels, args.device)
    matrices = []
    with zipfile.ZipFile(archive) as z:
        for start in range(0, len(rows), args.batch_size):
            images = []
            for r in rows[start:start + args.batch_size]:
                with Image.open(io.BytesIO(z.read("Experiment1_Image/" + r["filename"]))) as im:
                    images.append(ImageOps.exif_transpose(im).convert("RGB"))
            feats = image_vectors(model, processor, images, args.device)
            matrices.append((feats @ text.T).cpu().numpy())
            print(f"{start + len(images)}/{len(rows)}", flush=True)
    scores = np.concatenate(matrices)
    if scores.shape != (441, 97) or not np.isfinite(scores).all():
        raise ValueError("无效相似度矩阵。")
    results = rank_predictions(rows, labels, scores)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "clip_predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    np.savez_compressed(args.out / "similarities.npz", scores=scores,
                        labels=np.array(labels), filenames=np.array([r["filename"] for r in rows]))
    print("Top-1 disagrees with annotations:", sum(r["original_rank"] > 1 for r in results))


if __name__ == "__main__":
    main()
