"""Cross-encoder reranking of the hybrid top-N.

The hybrid retriever (BM25 + e5, weighted) already finds a gold passage in the top 5 for
almost every question, so the room left is at the very top of the list. A cross-encoder
reads the question and a passage together and gives one relevance score. For the hybrid
top-N we combine it with the hybrid score (both min-max normalised per question):

    score = (1 - alpha) * hybrid + alpha * cross_encoder        (alpha = 1: cross-encoder only)

Passages below rank N keep their hybrid order.

    python -m src.retrieval.rerank tune val500     # grid over model x N x alpha
    python -m src.retrieval.rerank run test        # final configuration, timed, saved

Cross-encoder scores are cached in data/rerank_cache/, so the grid only pays for the
model once per split. `run` always scores from scratch so that its timing is honest.
"""
import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np

from src.retrieval.common import RUNS_DIR, evaluate, load_split, passage_text, save_scored_run
from src.retrieval.dense import device
from src.utils import read_jsonl

MODELS = {
    "minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "bge-base": "BAAI/bge-reranker-base",
}
CACHE_DIR = "data/rerank_cache"
KS = (1, 3, 5, 10, 20, 50)

# Final configuration, chosen on val500 (see results/rerank_val500_tuning.csv)
FINAL = dict(model="bge-base", top_n=10, alpha=0.6)


def load_run(path):
    """{question_id: [(passage_id, score), ...]} best first."""
    return {r["question_id"]: [(x["passage_id"], x["score"]) for x in r["ranked"]] for r in read_jsonl(path)}


def minmax(x):
    x = np.asarray(x, dtype=float)
    span = x.max() - x.min()
    return (x - x.min()) / span if span > 0 else np.zeros_like(x)


class Reranker:
    def __init__(self, model="minilm", batch_size=32, max_length=512):
        from sentence_transformers import CrossEncoder
        self.model_name, self.batch_size, self.device = model, batch_size, device()
        self.ce = CrossEncoder(MODELS[model], device=self.device, max_length=max_length)
        self.ce.predict([("warm up", "warm up")])   # first call pays for loading kernels

    def score(self, questions, passages, first_stage, top_n):
        """Cross-encoder scores of each question's first-stage top_n.
        Returns ({question_id: {passage_id: score}}, seconds spent in the model)."""
        by_id = {p["passage_id"]: p for p in passages}
        out, seconds = {}, 0.0
        for q in questions:
            head = [pid for pid, _ in first_stage[q["question_id"]][:top_n]]
            pairs = [(q["question"], passage_text(by_id[pid])) for pid in head]
            t0 = time.perf_counter()
            s = self.ce.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
            seconds += time.perf_counter() - t0
            out[q["question_id"]] = dict(zip(head, map(float, s)))
        return out, seconds


def cached_scores(model, split, questions, passages, first_stage, top_n):
    path = Path(CACHE_DIR) / f"{model}__{split}__top{top_n}.json"
    if path.exists():
        return json.loads(path.read_text())
    scores, _ = Reranker(model).score(questions, passages, first_stage, top_n)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scores))
    return scores


def combine(first_stage, ce_scores, top_n, alpha):
    """Rerank each top_n by (1 - alpha) * first-stage + alpha * cross-encoder (min-max per question)."""
    out = {}
    for qid, ranked in first_stage.items():
        head, tail = ranked[:top_n], ranked[top_n:]
        pids = [pid for pid, _ in head]
        s = (1 - alpha) * minmax([sc for _, sc in head]) + alpha * minmax([ce_scores[qid][p] for p in pids])
        order = sorted(range(len(pids)), key=lambda i: -s[i])        # stable: ties keep hybrid order
        new_head = [(pids[i], float(s[i])) for i in order]
        floor = min((sc for _, sc in new_head), default=0.0)
        out[qid] = new_head + [(pid, floor - 1 - i) for i, (pid, _) in enumerate(tail)]
    return out


def write_csv(path, rows):
    Path(path).parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {path}")


def tune(split, models, top_ns, alphas, first_stage="hybrid"):
    questions, passages, _ = load_split(split)
    base = load_run(f"{RUNS_DIR}/{first_stage}__{split}.jsonl")
    rows = [{"model": "none", "top_n": 0, "alpha": 0.0, **evaluate(base, questions, passages, KS)}]
    for m in models:
        ce = cached_scores(m, split, questions, passages, base, max(top_ns))
        for n in top_ns:
            for a in alphas:
                r = evaluate(combine(base, ce, n, a), questions, passages, KS)
                rows.append({"model": m, "top_n": n, "alpha": a, **r})
                print(rows[-1], flush=True)
    write_csv(f"results/rerank_{split}_tuning.csv", rows)


def run(split, model, top_n, alpha, first_stage="hybrid"):
    """Final configuration: score from scratch (timed), save rerank__{split}.jsonl."""
    questions, passages, _ = load_split(split)
    base = load_run(f"{RUNS_DIR}/{first_stage}__{split}.jsonl")
    rr = Reranker(model)
    ce, seconds = rr.score(questions, passages, base, top_n)
    scored = combine(base, ce, top_n, alpha)
    save_scored_run(f"{RUNS_DIR}/rerank__{split}.jsonl", scored)
    print(f"-> {RUNS_DIR}/rerank__{split}.jsonl")
    dev = f"{rr.device} ({platform.machine()})"
    rows = [
        {"split": split, "retriever": first_stage, "model": "", "top_n": "", "alpha": "",
         **evaluate(base, questions, passages, KS), "ms_per_question": 0.0, "device": ""},
        {"split": split, "retriever": "rerank", "model": model, "top_n": top_n, "alpha": alpha,
         **evaluate(scored, questions, passages, KS),
         "ms_per_question": round(1000 * seconds / len(questions), 1), "device": dev},
    ]
    for r in rows:
        print(r)
    write_csv(f"results/rerank_{split}_recall.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune")
    t.add_argument("split")
    t.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    t.add_argument("--top-n", nargs="+", type=int, default=[5, 10, 20, 50])
    t.add_argument("--alphas", nargs="+", type=float, default=[round(0.1 * i, 1) for i in range(11)])
    r = sub.add_parser("run")
    r.add_argument("split")
    r.add_argument("--model", default=FINAL["model"], choices=list(MODELS))
    r.add_argument("--top-n", type=int, default=FINAL["top_n"])
    r.add_argument("--alpha", type=float, default=FINAL["alpha"])
    a = ap.parse_args()
    if a.cmd == "tune":
        tune(a.split, a.models, a.top_n, a.alphas)
    else:
        run(a.split, a.model, a.top_n, a.alpha)
