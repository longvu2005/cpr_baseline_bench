"""Frozen pooled SigLIP 2 features with the exact Proposed pixel/text policy."""

import os

from PIL import Image

from .scene_protocol import DIM, IMAGE_SIZE


class LetterboxProcessor:
    def __init__(self, processor, size=(IMAGE_SIZE, IMAGE_SIZE)):
        self.processor = processor
        self.size = tuple(size)

    def __call__(self, images, return_tensors="pt"):
        rows = images if isinstance(images, list) else [images]
        output = []
        for image in rows:
            width, height = image.size
            outer_width, outer_height = self.size
            if width * outer_height > height * outer_width:
                resized = outer_width, max(1, round(height / width * outer_width))
            else:
                resized = max(1, round(width / height * outer_height)), outer_height
            offset = tuple(round((outer - inner) * 0.5)
                           for outer, inner in zip(self.size, resized, strict=True))
            canvas = Image.new("RGB", self.size)
            canvas.paste(image.resize(resized, Image.Resampling.BICUBIC), offset)
            output.append(canvas)
        return self.processor(images=output, do_resize=False, return_tensors=return_tensors)


def encode_native_text(texts, device, *, batch_size=48, modules):
    """Match RCR encode_native_text, including long instructions and empty rows."""
    import torch
    from torch.nn import functional as F

    texts = list(texts)
    result = torch.zeros(len(texts), DIM)
    present = [i for i, text in enumerate(texts) if text]
    if not present:
        return result
    tokenizer, model = modules
    encoded = tokenizer(
        [texts[i] for i in present], add_special_tokens=False,
        truncation=False, verbose=False,
    )["input_ids"]
    ids, weights, owners = [], [], []
    for i, line in enumerate(encoded):
        for start in range(0, max(1, len(line)), 63):
            content = line[start:start + 63]
            ids.append(content + [1] + [0] * (63 - len(content)))
            weights.append(len(content) + 1)
            owners.append(i)
    with torch.inference_mode():
        pooled = torch.cat([
            model(input_ids=batch.to(device)).pooler_output.float().cpu()
            for batch in torch.tensor(ids).split(batch_size)
        ])
    out = torch.zeros(len(present), pooled.shape[-1])
    out.index_add_(0, torch.tensor(owners), pooled * torch.tensor(weights)[:, None])
    result[present] = F.normalize(out)
    return result


class Siglip2Encoder:
    """Load each frozen tower lazily inside the shared runtime."""

    def __init__(self, checkpoint, device, *, image_model=None, text_model=None,
                 processor=None, tokenizer=None):
        import torch

        self.checkpoint = str(checkpoint)
        self.device = torch.device(device)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.manual_seed(0)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        self.image_model, self.text_model = image_model, text_model
        self.processor, self.tokenizer = processor, tokenizer

    def images(self, images, batch_size=32):
        import torch
        from torch.nn import functional as F
        from transformers import AutoImageProcessor, SiglipVisionModel

        if self.image_model is None:
            self.image_model = SiglipVisionModel.from_pretrained(self.checkpoint, local_files_only=True)
        model = self.image_model.float().to(self.device).eval().requires_grad_(False)
        if (model.config.image_size != IMAGE_SIZE or model.config.patch_size != 16
                or model.config.hidden_size != DIM):
            raise ValueError("Expected the SigLIP 2 Base/16-256 vision tower")
        if self.processor is None:
            self.processor = LetterboxProcessor(AutoImageProcessor.from_pretrained(
                self.checkpoint, local_files_only=True, use_fast=False,
            ))
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                pixels = self.processor(images[start:start + batch_size])["pixel_values"].to(self.device)
                chunks.append(F.normalize(model(pixel_values=pixels).pooler_output.float(), dim=-1).cpu())
        return torch.cat(chunks) if chunks else torch.empty(0, DIM)

    def texts(self, texts, batch_size=48):
        from transformers import AutoTokenizer, SiglipTextModel

        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.checkpoint, local_files_only=True, use_fast=True,
            )
        if self.text_model is None:
            self.text_model = SiglipTextModel.from_pretrained(self.checkpoint, local_files_only=True)
        self.text_model = self.text_model.float().to(self.device).eval().requires_grad_(False)
        if (not self.tokenizer.is_fast or self.tokenizer.pad_token_id != 0
                or self.tokenizer.eos_token_id != 1 or self.tokenizer.padding_side != "right"
                or self.text_model.config.max_position_embeddings != 64
                or self.text_model.config.hidden_size != DIM):
            raise ValueError("Expected the native SigLIP 2 Base text tower and tokenizer")
        return encode_native_text(texts, self.device, batch_size=batch_size,
                                  modules=(self.tokenizer, self.text_model))
