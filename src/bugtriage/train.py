"""Contrastive fine-tuning of a sentence embedding model with in-batch negatives."""

from __future__ import annotations

import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from transformers import get_linear_schedule_with_warmup

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(name: str = DEFAULT_MODEL, device: str | None = None, max_len: int = 128) -> SentenceTransformer:
    model = SentenceTransformer(name, device=device or default_device())
    model.max_seq_length = max_len
    return model


def encode_train(model: SentenceTransformer, texts: list[str]) -> torch.Tensor:
    # sentence-transformers renamed tokenize() to preprocess() in newer versions
    prep = model.preprocess if hasattr(model, "preprocess") else model.tokenize
    feats = {k: (v.to(model.device) if torch.is_tensor(v) else v) for k, v in prep(texts).items()}
    return F.normalize(model(feats)["sentence_embedding"], dim=-1)


def contrastive_loss(a: torch.Tensor, p: torch.Tensor, h: torch.Tensor | None = None,
                     scale: float = 20.0) -> torch.Tensor:
    """Symmetric InfoNCE: row i should match column i; every other column is a negative.

    With hard negatives h (one per pair, as in DPR), each query is also scored against every
    hard negative in the batch; the reverse direction (positive -> query) is unchanged.
    """
    labels = torch.arange(len(a), device=a.device)
    sims = scale * a @ p.T
    if h is None:
        return 0.5 * (F.cross_entropy(sims, labels) + F.cross_entropy(sims.T, labels))
    sims_q = scale * a @ torch.cat([p, h]).T
    return 0.5 * (F.cross_entropy(sims_q, labels) + F.cross_entropy(sims.T, labels))


def finetune(pairs: list[tuple], base_model: str = DEFAULT_MODEL, epochs: int = 1,
             batch_size: int = 64, lr: float = 2e-5, seed: int = 42, max_len: int = 128,
             device: str | None = None, max_steps: int | None = None, log_every: int = 0):
    """Train a fresh copy of `base_model` on (query, duplicate) text pairs. Returns (model, losses)."""
    set_seed(seed)
    model = load_model(base_model, device, max_len)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    # batches of size 1 are skipped (in-batch negatives need at least 2), so count only real batches
    steps_per_epoch = len(pairs) // batch_size + (1 if len(pairs) % batch_size >= 2 else 0)
    total = max_steps or steps_per_epoch * epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    use_amp = model.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(seed)
    losses, step = [], 0
    model.train()
    while step < total:
        order = rng.permutation(len(pairs))   # reshuffle every epoch
        for i in range(0, len(order), batch_size):
            batch = [pairs[j] for j in order[i:i + batch_size]]
            if len(batch) < 2:
                continue
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                a = encode_train(model, [x[0] for x in batch])
                p = encode_train(model, [x[1] for x in batch])
                # Items may be (query, positive) or (query, positive, hard_negative)
                h = encode_train(model, [x[2] for x in batch]) if len(batch[0]) == 3 else None
            loss = contrastive_loss(a.float(), p.float(), None if h is None else h.float())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
            step += 1
            if log_every and step % log_every == 0:
                print(f"step {step}/{total}  loss {np.mean(losses[-log_every:]):.3f}")
            if step >= total:
                break
    model.eval()
    return model, losses
