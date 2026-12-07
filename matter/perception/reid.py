"""DINOv2 appearance embeddings for re-linking object IDs, and CLIP material fallback."""
from __future__ import annotations
import numpy as np


class DinoEmbedder:
    def __init__(self, cfg: dict):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        self.torch = torch
        self.device = torch.device(cfg["perception"]["device"])
        name = cfg["perception"]["dinov2"]
        self.proc = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.device).eval()

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, self.model.config.hidden_size), np.float32)
        x = self.proc(images=crops, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            h = self.model(**x).last_hidden_state[:, 0]
        h = self.torch.nn.functional.normalize(h, dim=-1)
        return h.cpu().numpy()


class ClipMaterial:
    """Zero-shot material fallback for nouns outside the lexicon (weak; ambiguous -> unknown)."""
    LABELS = {"rigid": "a photo of a solid rigid object", "liquid": "a photo of a liquid",
              "deformable": "a photo of a soft deformable object such as cloth or paper",
              "plume": "a photo of smoke, steam or fire", "granular": "a photo of powder, sand or grains"}

    def __init__(self, cfg: dict):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.device = torch.device(cfg["perception"]["device"])
        name = cfg["perception"]["clip"]
        self.model = CLIPModel.from_pretrained(name).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(name)

    def classify(self, crop: np.ndarray, margin: float = 0.15) -> str:
        texts = list(self.LABELS.values())
        x = self.proc(text=texts, images=[crop], return_tensors="pt", padding=True).to(self.device)
        with self.torch.inference_mode():
            p = self.model(**x).logits_per_image.softmax(-1)[0].cpu().numpy()
        o = np.argsort(p)[::-1]
        return list(self.LABELS)[o[0]] if p[o[0]] - p[o[1]] >= margin else "unknown"

    def text_embed(self, texts: list[str]) -> np.ndarray:
        """512-d caption embeddings for the M0+Cap baseline."""
        x = self.proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        with self.torch.inference_mode():
            e = self.model.get_text_features(**x)
        e = getattr(e, "pooler_output", e)      # transformers 5 returns BaseModelOutputWithPooling (projected embeds)
        return self.torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
