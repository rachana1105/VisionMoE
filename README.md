# VisionMoE — Showcase

### Task-Adaptive Mixture of Lightweight Experts for Compact Vision-Language Models

> **This is a public showcase repository.** It presents the architecture, the
> approach, and the real results, with illustrative code excerpts. The complete,
> runnable implementation (data streaming, feature caching, training, evaluation,
> tests, and the Kaggle notebook) lives in a private repository — happy to share
> access on request.

Different visual questions need different skills — reading text (OCR), reasoning
about positions (spatial), or recognising objects (general). A single shared
adapter forces these through one pathway and they interfere. **VisionMoE** routes
each image–question pair to a small specialised expert around a **frozen** compact
VLM, keeping trained parameters and per-sample compute tiny.

**Research question:** *Can a compact frozen VLM with specialised lightweight
experts and a learned router outperform a single shared adapter under a comparable
trainable-parameter budget?*

---

## Architecture

```mermaid
flowchart TD
    A[Image + Question] --> B[Frozen SmolVLM-256M]
    B -->|pooled feature, cached once| C[Task Router]
    C -->|P_ocr| D[OCR Expert]
    C -->|P_spatial| E[Spatial Expert]
    C -->|P_general| F[General Expert]
    D --> G[Gated Fusion]
    E --> G
    F --> G
    G --> H[Answer Head - fixed vocab]
    H --> I[Answer]
    style B fill:#264653,color:#fff
    style C fill:#2a9d8f,color:#fff
    style G fill:#e9c46a,color:#000
```

## Pipeline (train once, cache, then iterate fast)

```mermaid
flowchart LR
    subgraph Once
        A[Stream TextVQA + VQAv2] --> B[Balance by task]
        B --> C[Frozen SmolVLM]
        C --> D[(Cached features .pt)]
    end
    subgraph Fast
        D --> E[Train router + experts + head]
        E --> F[Closed-vocab evaluation]
        F --> G[Routing + accuracy metrics]
    end
    style C fill:#264653,color:#fff
    style D fill:#e9c46a,color:#000
```

## Demo

![demo](assets/demo.png)

**Why this is efficient:** because SmolVLM is frozen, its pooled feature for a
given (image, question) never changes during training. Run it **once** to cache a
feature per sample, then train the tiny router + experts + head on cached tensors.
Each epoch takes well under a second on a T4 — the whole reference training run is
**0.6 seconds**.

---

## Results (reference run)

Real numbers from the private notebook on a Kaggle T4, with a deliberately small
dataset — **80 train / 20 val per task** (240 / 60 total), backbone
`SmolVLM-256M-Instruct`. This is a **proof-of-concept, not a benchmark**: on 60
validation samples the signal is small and noisy. Shown honestly.

![results](assets/results_panel.png)

| Model | Validation Accuracy |
| --- | --- |
| Shared Adapter | 22.2% |
| **VisionMoE** | **29.6%** |

- Per-task (VisionMoE): OCR **0.0%**, spatial **33.3%**, general **33.3%**
- Router task-accuracy **55.0%** (vs 33% chance) — learned real task separation
- Expert utilisation: OCR 41.7% · spatial 30.0% · general 28.3% — **no collapse**
- Closed-vocab coverage 45.0% (share of val answers in the train-built vocabulary)

**Honest reading:** VisionMoE edged the shared adapter by ~7 points and the router
didn't collapse — encouraging signals. But OCR accuracy is 0% (open-ended text
answers rarely fall inside a 164-word vocabulary from 240 samples) and the best
epoch was epoch 1. Both are symptoms of the tiny data scale. The next step is to
scale to thousands of samples per task before drawing conclusions; the pipeline is
built to do exactly that by changing two numbers.

---

## Core code (illustrative excerpts)

Full implementation in the private repo. These show the essence:

**The VisionMoE forward pass** — [`snippets/model_core.py`](snippets/model_core.py):

```python
def forward(self, x):
    router_logits = self.router(x)
    probs = F.softmax(router_logits, dim=-1)                    # P(expert)

    expert_out = torch.stack([e(x) for e in self.experts], 1)   # (B, E, D)
    mixture = (expert_out * probs.unsqueeze(-1)).sum(1)         # weighted mix

    gate = self.gate(torch.cat([x, mixture], dim=-1))          # trainable gate
    fused = x + gate * mixture                                 # gated residual
    return self.answer_head(fused), router_logits, probs
```

**The training objective** — [`snippets/training_objective.py`](snippets/training_objective.py):

```
L = L_answer + 0.30 · L_router + 0.05 · L_balance
```
where `L_router` supervises the router with task labels and `L_balance` keeps
expert usage away from collapse.

---

## Tech stack

`PyTorch` · `Hugging Face Transformers` (SmolVLM via `AutoModelForImageTextToText`)
· `datasets` (streaming) · `Gradio` demo · trained and evaluated on a single
**Kaggle T4**.

## What's in this repo

The full project structure is included below — `src/visionmoe/` (`data.py`,
`backbone.py`, `models.py`, `train.py`), the reference Kaggle notebook, and the
test suite — so the architecture, design, and engineering practices (typing,
docstrings, tests, early stopping, closed-vocab evaluation) are all visible.
The core implementation inside each function is left as `# TODO` rather than
filled in; the two files under `snippets/` above are the exception, kept as
small illustrative excerpts. A complete, runnable version is available
privately on request.

## Limitations & next steps

Tiny reference data (noisy); closed-vocabulary VQA (penalises OCR); experts adapt
pooled features, not internal layers; single backbone / three experts / single
GPU. Next: scale data ~50×, add generative evaluation, try sparse top-k routing
with a straight-through estimator, insert experts at internal SmolVLM layers.

## License

MIT — see [LICENSE](LICENSE).
