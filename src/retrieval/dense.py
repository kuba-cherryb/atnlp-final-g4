"""Dense retrieval: bi-encoders from sentence-transformers.

Passages and questions are embedded separately; a passage's score is the similarity
(dot product of normalised vectors = cosine, or raw dot product for DPR) to the question.
Embeddings are cached in data/embeddings/ so each model encodes a split only once.
"""
from pathlib import Path

import numpy as np
import torch

from src.retrieval.common import passage_text, rank

EMB_DIR = "data/embeddings"

# short name -> (Hugging Face model id(s), question prefix, passage prefix, normalise)
MODELS = {
    "bge-small": ("BAAI/bge-small-en-v1.5",
                  "Represent this sentence for searching relevant passages: ", "", True),
    "bge-base":  ("BAAI/bge-base-en-v1.5",
                  "Represent this sentence for searching relevant passages: ", "", True),
    "e5-base":   ("intfloat/e5-base-v2", "query: ", "passage: ", True),
    "minilm":    ("sentence-transformers/multi-qa-MiniLM-L6-cos-v1", "", "", True),
    # DPR: two encoders (question / context) trained on Natural Questions, dot product
    "dpr":       (("sentence-transformers/facebook-dpr-question_encoder-single-nq-base",
                   "sentence-transformers/facebook-dpr-ctx_encoder-single-nq-base"), "", "", False),
}


def device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


class DenseRetriever:
    def __init__(self, model="bge-small", title=True, batch_size=16):
        from sentence_transformers import SentenceTransformer
        self.model_name, self.title, self.batch_size = model, title, batch_size
        ids, self.q_prefix, self.p_prefix, self.normalize = MODELS[model]
        q_id, p_id = ids if isinstance(ids, tuple) else (ids, ids)
        self.q_enc = SentenceTransformer(q_id, device=device())
        self.p_enc = self.q_enc if p_id == q_id else SentenceTransformer(p_id, device=device())

    def name(self):
        return f"dense_{self.model_name}_t{int(self.title)}"

    def _encode(self, enc, texts):
        return enc.encode(texts, batch_size=self.batch_size, normalize_embeddings=self.normalize,
                          convert_to_numpy=True, show_progress_bar=len(texts) > 1000).astype(np.float32)

    def fit(self, pools, split):
        """Embed (or load cached) passages of a split, in pool order."""
        path = Path(EMB_DIR) / f"{self.model_name}_t{int(self.title)}__{split}.npy"
        order = [p for pool in pools.values() for p in pool]
        if path.exists():
            emb = np.load(path)
        else:
            emb = self._encode(self.p_enc, [self.p_prefix + passage_text(p, self.title) for p in order])
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, emb)
        assert len(emb) == len(order), "cached embeddings do not match the passages file"
        self.emb, start = {}, 0
        for q, pool in pools.items():
            self.emb[q] = emb[start:start + len(pool)]
            start += len(pool)
        return self

    def retrieve(self, questions, pools):
        qv = self._encode(self.q_enc, [self.q_prefix + q["question"] for q in questions])
        return {q["question_id"]: rank(pools[q["question_id"]], self.emb[q["question_id"]] @ v)
                for q, v in zip(questions, qv)}
