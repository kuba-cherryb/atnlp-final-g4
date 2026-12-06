"""Shared helpers for the retrievers: loading a split, saving runs with scores, evaluation.

Every retriever ranks the passages of one question's own pool (its evidence documents),
so a retriever is just a function that gives a score to each passage of the pool.
"""
import time

from src.utils import read_jsonl, write_jsonl
from src.eval import gold_passages, recall_at_k

DATA_DIR = "data/processed"
RUNS_DIR = "runs/retrieval"


def load_split(split, data_dir=DATA_DIR):
    """(questions, passages, pools) where pools = {question_id: [passage, ...]} in document order."""
    questions = read_jsonl(f"{data_dir}/{split}_questions.jsonl")
    passages = read_jsonl(f"{data_dir}/{split}_passages.jsonl")
    pools = {}
    for p in passages:
        pools.setdefault(p["question_id"], []).append(p)
    return questions, passages, pools


def passage_text(p, title=True):
    """Text a retriever sees: the article title (optional) and the passage body."""
    return f"{p['doc_title']}. {p['text']}" if title else p["text"]


def rank(pool, scores):
    """Sort a pool by score, best first. Ties keep document order (stable sort)."""
    order = sorted(range(len(pool)), key=lambda i: -scores[i])
    return [(pool[i]["passage_id"], float(scores[i])) for i in order]


def save_scored_run(path, scored):
    """{question_id: [(passage_id, score), ...]} -> ranking file in the shared format."""
    write_jsonl(path, [
        {"question_id": q, "ranked": [{"passage_id": pid, "score": s} for pid, s in ranked]}
        for q, ranked in scored.items()
    ])


def to_run(scored):
    """Drop the scores: {question_id: [passage_id, ...]}, as recall_at_k expects."""
    return {q: [pid for pid, _ in ranked] for q, ranked in scored.items()}


def evaluate(scored, questions, passages, ks=(1, 5, 10, 20, 50)):
    qids = [q["question_id"] for q in questions]
    return recall_at_k(to_run(scored), gold_passages(passages), qids, ks)


def timed(fn, *args, **kwargs):
    """(result, seconds)"""
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0
