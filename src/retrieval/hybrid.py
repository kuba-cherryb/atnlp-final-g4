"""Hybrid retrieval: fuse several rankings of the same pools.

- rrf:      reciprocal rank fusion, score = sum_i w_i / (c + rank_i)  (Cormack et al., 2009)
- weighted: per-question min-max normalised scores, score = sum_i w_i * norm_score_i
"""
from src.retrieval.common import rank


def _by_pid(ranked):
    return {pid: (r, s) for r, (pid, s) in enumerate(ranked, 1)}


def fuse(runs, pools, weights=None, method="rrf", c=60):
    """runs: list of {question_id: [(passage_id, score), ...]}; returns the same format."""
    weights = weights or [1.0] * len(runs)
    out = {}
    for qid in runs[0]:
        pool = pools[qid]
        total = [0.0] * len(pool)
        for run, w in zip(runs, weights):
            info = _by_pid(run[qid])
            if method == "rrf":
                vals = [1.0 / (c + info[p["passage_id"]][0]) for p in pool]
            else:
                raw = [info[p["passage_id"]][1] for p in pool]
                lo, hi = min(raw), max(raw)
                vals = [(x - lo) / (hi - lo) if hi > lo else 0.0 for x in raw]
            total = [t + w * v for t, v in zip(total, vals)]
        out[qid] = rank(pool, total)
    return out


def position_prior(pools):
    """A 'run' that scores passages by their position in the document (earlier = higher).
    Lets the fusion use the strong lead bias of Wikipedia articles."""
    out = {}
    for qid, pool in pools.items():
        scores = [-int(p["passage_id"].rsplit("#", 1)[1]) for p in pool]
        out[qid] = rank(pool, scores)
    return out
