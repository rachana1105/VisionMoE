"""VisionMoE: Task-Adaptive Mixture of Lightweight Experts for compact VLMs.

Public API::

    from visionmoe.data import load_balanced_records, build_answer_vocab, TASKS
    from visionmoe.backbone import SmolVLMFeatureExtractor, cache_features
    from visionmoe.models import VisionMoE, SharedAdapter
    from visionmoe.train import make_loaders, train_moe, train_shared, evaluate_moe
"""
__version__ = "0.1.0"

from .data import TASKS, TASK_TO_ID  # noqa: F401
