"""Fast tests for the VisionMoE package (no network / no SmolVLM download)."""
import torch

from visionmoe.data import (TASKS, build_answer_vocab, is_spatial,
                            majority_answer, make_record)
from visionmoe.models import SharedAdapter, VisionMoE, count_parameters
from visionmoe.train import evaluate_moe, make_loaders, train_moe


def _cache(n, d=64, v=20):
    return {"features": torch.randn(n, d),
            "labels": torch.randint(0, v, (n,)),
            "task_ids": torch.randint(0, 3, (n,)),
            "questions": ["q"] * n, "answers": ["a"] * n}


def test_is_spatial():
    assert is_spatial("What is to the left of the car?")
    assert not is_spatial("What colour is the sky?")


def test_majority_answer_handles_schemas():
    assert majority_answer(["yes", "yes", "no"]) == "yes"
    assert majority_answer([{"answer": "cat"}, {"answer": "cat"}]) == "cat"
    assert majority_answer([]) is None


def test_vocab_has_unk_first():
    recs = [{"answer": "cat"}, {"answer": "dog"}]
    vocab = build_answer_vocab(recs)
    assert vocab[0] == "<unk>"
    assert "cat" in vocab and "dog" in vocab


def test_make_record_rejects_empty():
    from PIL import Image
    assert make_record(Image.new("RGB", (8, 8)), "q", "a", "ocr") is not None
    assert make_record(None, "q", "a", "ocr") is None
    assert make_record(Image.new("RGB", (8, 8)), "q", "", "ocr") is None


def test_moe_forward_shapes():
    m = VisionMoE(64, 20)
    logits, router_logits, probs = m(torch.randn(5, 64))
    assert logits.shape == (5, 20)
    assert router_logits.shape == (5, 3)
    assert torch.allclose(probs.sum(-1), torch.ones(5), atol=1e-5)


def test_moe_has_more_capacity_than_shared():
    assert count_parameters(VisionMoE(64, 20)) > count_parameters(SharedAdapter(64, 20))


def test_train_and_eval_run():
    tr, va = _cache(60), _cache(24)
    tl, vl = make_loaders(tr, va)
    m = VisionMoE(64, 20)
    hist = train_moe(m, tl, vl, "cpu", max_epochs=2, verbose=False)
    assert len(hist) >= 1
    metrics = evaluate_moe(m, vl, "cpu")
    assert set(TASKS).issubset({k.replace("_accuracy", "") for k in metrics if k.endswith("_accuracy")})
