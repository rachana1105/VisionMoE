"""Dataset loading and task labelling for VisionMoE.

Three visual-reasoning skills are drawn from public VQA datasets and streamed
(no full download) into balanced, per-task subsets:

* ``ocr``     -> TextVQA           (reading text in images)
* ``spatial`` -> VQAv2, filtered   (questions containing spatial terms)
* ``general`` -> VQAv2, remainder  (objects, colours, attributes, scenes)

Every record is normalised to a common dict so the rest of the pipeline is
dataset-agnostic. Task labels are kept only for router supervision and
evaluation; the learned router never sees them at inference.

The dataset identifiers below were verified working on Kaggle (streaming) in the
reference run. If an id stops resolving, update ``OCR_DATASET`` / ``VQA_DATASET``
here in one place.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from PIL import Image

TASKS = ["ocr", "spatial", "general"]
TASK_TO_ID = {name: i for i, name in enumerate(TASKS)}

# Verified working via streaming in the reference Kaggle run.
OCR_DATASET = "lmms-lab-encoder/textvqa"
VQA_DATASET = "lmms-lab-encoder/VQAv2"

SPATIAL_TERMS = [
    "left", "right", "above", "below", "behind", "in front",
    "next to", "beside", "under", "on top", "between", "near",
    "closest", "farthest",
]


def clean_answer(x) -> str:
    """Lowercase/strip an answer string."""
    return str(x).strip().lower()


def majority_answer(values) -> Optional[str]:
    """Return the most common non-empty answer from a VQA answer list.

    Handles both plain-string lists (VQAv2 ``answers``) and list-of-dict
    schemas (``[{"answer": ...}]``).
    """
    if not values:
        return None
    cleaned = []
    for item in values:
        if isinstance(item, dict):
            item = item.get("answer", "")
        item = clean_answer(item)
        if item:
            cleaned.append(item)
    if not cleaned:
        return None
    return Counter(cleaned).most_common(1)[0][0]


def is_spatial(question: str) -> bool:
    """True if the question contains a spatial-reasoning term."""
    q = question.lower()
    return any(term in q for term in SPATIAL_TERMS)


def prepare_image(image) -> Optional[Image.Image]:
    """Coerce an arbitrary image object to an RGB PIL image, or None."""
    if image is None:
        return None
    if not isinstance(image, Image.Image):
        try:
            image = Image.fromarray(np.asarray(image))
        except Exception:
            return None
    return image.convert("RGB")


@dataclass
class Record:
    """A single normalised VQA sample."""

    image: Image.Image
    question: str
    answer: str
    task: str
    task_id: int


def make_record(image, question, answer, task) -> Optional[dict]:
    """Build a normalised record dict, or None if any field is unusable."""
    image = prepare_image(image)
    if image is None or not question or not answer:
        return None
    return {
        "image": image,
        "question": str(question),
        "answer": clean_answer(answer),
        "task": task,
        "task_id": TASK_TO_ID[task],
    }


def load_balanced_records(
    train_per_task: int = 80,
    val_per_task: int = 20,
    seed: int = 42,
    verbose: bool = True,
):
    """Stream and build balanced train/val record lists for all three tasks.

    Returns ``(train_records, val_records)``. Requires network access and the
    ``datasets`` library. Uses streaming so nothing is fully downloaded.
    """
    # TODO: stream TextVQA for the "ocr" task and VQAv2 for "spatial"/"general"
    # (split by whether the question contains a spatial term), bucket samples
    # deterministically by image_id into train/val, and stop once each task
    # has train_per_task / val_per_task balanced samples.
    raise NotImplementedError


def build_answer_vocab(train_records: List[dict]) -> List[str]:
    """Build the fixed answer vocabulary from the TRAIN split only.

    Index 0 is always ``<unk>`` so unseen answers map to a real class. This vocab
    must be saved and reused verbatim for val/test/deployment.
    """
    return ["<unk>"] + sorted(set(x["answer"] for x in train_records))
