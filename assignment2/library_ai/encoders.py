"""Local multilingual E5 and CLIP encoders. All public methods return unit rows."""
from __future__ import annotations

import hashlib
from functools import cached_property
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


# Pin both the Hub revisions and the digest of every weight file, including
# the multilingual text projection trained to match OpenAI's visual features.
E5 = "intfloat/multilingual-e5-small"
CLIP_TEXT = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
CLIP_IMAGE = "openai/clip-vit-base-patch32"
REVISIONS = {
    E5: "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    CLIP_TEXT: "58edf8cada9e398793dca955574a48cbb7f18be2",
    CLIP_IMAGE: "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
}
WEIGHTS = {
    E5: {
        "model.safetensors": "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
    },
    CLIP_TEXT: {
        "model.safetensors": "7b968c09938603158413ea2c91af82e82158ebb6db901a6cf97c28ce7d7ebc6d",
        "2_Dense/model.safetensors": "d12568dc7300970a4d3dbb49068ad16cd89b99840b74b026f8e48071e9414f74",
    },
    CLIP_IMAGE: {
        "pytorch_model.bin": "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
    },
}
_TOKENIZER = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
CONFIGS = {
    E5: (*_TOKENIZER, "sentencepiece.bpe.model"),
    CLIP_TEXT: (*_TOKENIZER, "vocab.txt", "2_Dense/config.json"),
    CLIP_IMAGE: ("config.json", "preprocessor_config.json"),
}


def _model_dir(root: Path, repo: str) -> Path:
    folder = root / repo.split("/")[-1]
    for name in (*CONFIGS[repo], *WEIGHTS[repo]):
        path = folder / name
        if not path.is_file():
            from huggingface_hub import hf_hub_download

            try:
                hf_hub_download(
                    repo_id=repo, filename=name, revision=REVISIONS[repo],
                    local_dir=folder, cache_dir=root / ".hub", token=False,
                )
            except OSError as exc:
                raise RuntimeError(f"缺少模型文件 {path}，无法从 {repo} 下载。") from exc
        if name in WEIGHTS[repo]:
            sha = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    sha.update(block)
            if sha.hexdigest() != WEIGHTS[repo][name]:
                raise ValueError(f"模型权重 SHA-256 校验失败，请检查文件 {path}")
    return folder


class Encoders:
    """Load each model only on first use. Never send library content to the Hub."""

    def __init__(self, home: Path, device="auto"):
        self.root = Path(home) / "models"
        self._requested_device = device

    @cached_property
    def device(self):
        import torch

        name = self._requested_device
        if name == "auto":
            name = "cuda" if torch.cuda.is_available() else "cpu"
        dev = torch.device(name)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用，请使用 cpu 或 auto。")
        return dev

    def _load_text(self, repo):
        from transformers import AutoModel, AutoTokenizer

        folder = _model_dir(self.root, repo)
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True)
        projection = None
        if repo == CLIP_TEXT:
            from safetensors.torch import load_file

            # 2_Dense uses an identity activation and no bias.
            weights = load_file(str(folder / "2_Dense" / "model.safetensors"))
            projection = weights["linear.weight"].to(self.device)
        return tokenizer, model.eval().to(self.device), projection

    @cached_property
    def _e5(self):
        return self._load_text(E5)

    @cached_property
    def _clip_text(self):
        return self._load_text(CLIP_TEXT)

    @cached_property
    def _vision(self):
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        folder = _model_dir(self.root, CLIP_IMAGE)
        processor = CLIPImageProcessor.from_pretrained(folder, local_files_only=True)
        # Load only the vision tower and its projection from the joint checkpoint.
        model = CLIPVisionModelWithProjection.from_pretrained(
            folder, local_files_only=True, use_safetensors=False, weights_only=True,
        )
        return processor, model.eval().to(self.device)

    def text(self, texts: list[str], query: bool = False) -> np.ndarray:
        """Embed document passages or search queries with the E5 task prefix."""
        prefix = "query: " if query else "passage: "
        return self._encode([prefix + text for text in texts], E5)

    def image_query(self, texts: list[str]) -> np.ndarray:
        """Embed natural language directly into the CLIP image space."""
        return self._encode(texts, CLIP_TEXT)

    def images(self, images: list[Image.Image]) -> np.ndarray:
        return self._encode(images, CLIP_IMAGE)

    def _encode(self, items, repo: str) -> np.ndarray:
        rows = np.empty((len(items), 384 if repo == E5 else 512), dtype=np.float32)
        if not items:
            return rows

        import torch
        import torch.nn.functional as F

        cuda = self.device.type == "cuda"
        order = list(range(len(items)))
        if repo == CLIP_IMAGE:
            processor, model = self._vision
            batch_size = 32 if cuda else 8
        else:
            tokenizer, model, projection = self._e5 if repo == E5 else self._clip_text
            max_len = 512 if repo == E5 else 128
            # Group comparable lengths to reduce padding, then restore input order.
            order.sort(key=lambda i: len(items[i]))
            batch_size = 64 if cuda else 12

        with torch.inference_mode():
            for start in range(0, len(order), batch_size):
                indices = order[start:start + batch_size]
                batch = [items[i] for i in indices]
                if repo == CLIP_IMAGE:
                    rgb = [ImageOps.exif_transpose(im).convert("RGB") for im in batch]
                    pixels = processor(images=rgb, return_tensors="pt").pixel_values.to(self.device)
                    with torch.autocast("cuda", enabled=cuda):
                        vector = model(pixel_values=pixels).image_embeds.float()
                else:
                    tokens = tokenizer(
                        batch, padding=True, truncation=True, max_length=max_len,
                        return_tensors="pt",
                    ).to(self.device)
                    with torch.autocast("cuda", enabled=cuda):
                        hidden = model(**tokens).last_hidden_state
                    # Reduce in FP32, excluding padding from the sum and count.
                    mask = tokens["attention_mask"].unsqueeze(-1)
                    vector = (hidden.float() * mask).sum(1) / mask.sum(1).clamp_min(1)
                    if projection is not None:
                        vector = F.linear(vector, projection)
                rows[indices] = F.normalize(vector, dim=1).cpu().numpy()
        if not np.isfinite(rows).all() or np.any(np.linalg.norm(rows, axis=1) < 0.99):
            raise ValueError(f"{repo} 输出了无效的向量。")
        return rows
