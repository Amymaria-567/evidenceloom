"""BERT-family models: sentence embeddings for similarity, and NLI for agreement or conflict.

Similarity finds sentences about the same thing. It cannot tell "X raises Y" from
"X lowers Y", which score as very similar, so a separate NLI model judges each pair.
"""
from __future__ import annotations

import os
import re
import threading

import numpy as np

from .config import Settings

_ABBREV = r"(?<!\bet al)(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<!\bDr)(?<!\bFig)(?<!\bcf)(?<!\bNo)(?<!\b[A-Z])"
_SPLIT = re.compile(_ABBREV + r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


# Section labels at the start of a sentence in a structured abstract, such as "RESULTS:".
_LABEL = re.compile(r"^(?:[A-Z][A-Z /&,]{3,60}:|(?:Background|Introduction|Purpose|Objectives?|Aims?|Methods?|"
                    r"Results?|Findings|Conclusions?|Discussion|Context)(?::|\s(?=[A-Z])))\s*")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences that each occur verbatim in it, without section labels."""
    out: list[str] = []
    for line in text.split("\n"):
        out += [s for s in (_LABEL.sub("", part.strip()) for part in _SPLIT.split(line)) if s]
    return out


class NLP:
    def __init__(self, settings: Settings):
        self.s = settings
        self._emb = self._nli = None
        self._lock = threading.RLock()
        self._vectors: dict[str, np.ndarray] = {}   # embeddings already computed

    def _load_embedder(self):
        with self._lock:
            if self._emb is None:
                from transformers import AutoModel, AutoTokenizer
                name = self.s.embedding_model
                self._emb = (AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval())
        return self._emb

    def _load_nli(self):
        with self._lock:
            if self._nli is None:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
                name = self.s.nli_model
                model = AutoModelForSequenceClassification.from_pretrained(name).eval()
                labels = {v.lower(): k for k, v in model.config.id2label.items()}
                order = [labels["entailment"], labels["neutral"], labels["contradiction"]]
                self._nli = (AutoTokenizer.from_pretrained(name), model, order)
        return self._nli

    def embed(self, texts: list[str], batch: int = 16) -> np.ndarray:
        """Unit-length mean-pooled embeddings, so a dot product is the cosine."""
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        import torch
        torch.set_num_threads(os.cpu_count() or 4)      # about a quarter faster here than one thread per core
        tok, model = self._load_embedder()
        with self._lock, torch.inference_mode():
            # Similar lengths go together, so little time is spent on padding.
            new = sorted({t for t in texts if t not in self._vectors}, key=len)
            for i in range(0, len(new), batch):
                enc = tok(new[i:i + batch], padding=True, truncation=True, max_length=256,
                          return_tensors="pt")
                hidden = model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                unit = torch.nn.functional.normalize(pooled, dim=1).numpy()
                self._vectors.update(zip(new[i:i + batch], unit))
            return np.vstack([self._vectors[t] for t in texts])

    def nli(self, pairs: list[tuple[str, str]], batch: int = 8) -> np.ndarray:
        """Rows of (entailment, neutral, contradiction) for (premise, hypothesis) pairs."""
        if not pairs:
            return np.zeros((0, 3), dtype=np.float32)
        import torch
        torch.set_num_threads(os.cpu_count() or 4)
        tok, model, order = self._load_nli()
        by_length = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        out = np.zeros((len(pairs), 3), dtype=np.float32)
        with self._lock, torch.inference_mode():
            for i in range(0, len(pairs), batch):
                idx = by_length[i:i + batch]
                enc = tok([pairs[j][0] for j in idx], [pairs[j][1] for j in idx], padding=True,
                          truncation=True, max_length=384, return_tensors="pt")
                out[idx] = torch.softmax(model(**enc).logits, dim=1).numpy()[:, order]
        return out
