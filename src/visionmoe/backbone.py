"""Frozen SmolVLM backbone and cached feature extraction.

The key efficiency idea of this project: SmolVLM is frozen, so its pooled
multimodal feature for a given (image, question) never changes during training.
We therefore run SmolVLM **once** to cache a fixed-length feature per sample, then
train the tiny router + experts + head on those cached tensors. On a T4 this
turns each training epoch from minutes into well under a second.

The backbone is ``HuggingFaceTB/SmolVLM-256M-Instruct`` (smallest practical
SmolVLM). Features are the attention-masked mean of the last hidden state.
"""
from __future__ import annotations

import logging
from typing import List, Tuple

import torch
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"


class SmolVLMFeatureExtractor:
    """Loads a frozen SmolVLM and extracts pooled multimodal features."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str = "cuda",
                 max_side: int = 512) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_id = model_id
        self.device = device if torch.cuda.is_available() else "cpu"
        self.max_side = max_side

        self.processor = AutoProcessor.from_pretrained(model_id)
        # transformers 5.x prefers `dtype=`; fall back to torch_dtype on 4.x.
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id, dtype=dtype, low_cpu_mem_usage=True).to(self.device)
        except TypeError:
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id, torch_dtype=dtype, low_cpu_mem_usage=True).to(self.device)

        self.model.eval()
        n_frozen = 0
        for p in self.model.parameters():
            p.requires_grad = False
            n_frozen += p.numel()
        self.feature_dim = self._probe_feature_dim()
        logger.info("Loaded %s | frozen params=%s | feature_dim=%d",
                    model_id, f"{n_frozen:,}", self.feature_dim)

    def _resize(self, image: Image.Image) -> Image.Image:
        image = image.convert("RGB").copy()
        w, h = image.size
        scale = min(1.0, self.max_side / max(w, h))
        if scale < 1:
            image = image.resize((int(w * scale), int(h * scale)),
                                 Image.Resampling.LANCZOS)
        return image

    @torch.inference_mode()
    def extract(self, image: Image.Image, question: str) -> torch.Tensor:
        """Return a (feature_dim,) pooled feature for one (image, question)."""
        # TODO: resize the image, build the chat-template prompt, run it
        # through the frozen model with output_hidden_states=True, and
        # mean-pool the last hidden state over the attention mask.
        raise NotImplementedError

    def _probe_feature_dim(self) -> int:
        dummy = Image.new("RGB", (64, 64), (128, 128, 128))
        return int(self.extract(dummy, "What is this?").shape[0])


def cache_features(
    extractor: SmolVLMFeatureExtractor,
    records: List[dict],
    answer_to_id: dict,
    progress: bool = True,
) -> dict:
    """Extract and stack features for a record list into a cache dict.

    Returns a dict with tensors ``features`` (N, D), ``labels`` (N,),
    ``task_ids`` (N,) plus the raw ``questions`` / ``answers`` lists.
    """
    # TODO: call extractor.extract() over `records`, mapping each answer to
    # its vocab id (0 == <unk> for unseen answers), and stack everything
    # into the returned tensors. Periodically clears the CUDA cache.
    raise NotImplementedError
