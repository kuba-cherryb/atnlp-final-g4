"""Run the retrievers on a split, write runs/retrieval/{method}__{split}.jsonl and print Recall@k.

    python -m src.retrieval.run val500                     # all methods
    python -m src.retrieval.run test --methods bm25 dense
"""
import argparse
import csv
from pathlib import Path

from src.retrieval.common import RUNS_DIR, evaluate, load_split, save_scored_run, timed
from src.retrieval.hybrid import fuse
from src.retrieval.sparse import SparseRetriever
from src.eval import lead_run

# Final configurations, chosen on val500 (see results/retrieval_val500_tuning.csv)
BM25 = dict(method="bm25", k1=1.2, b=0.75, idf="split", title=True, stem=True, stopwords=True)
TFIDF = dict(method="tfidf", idf="pool", title=False, stem=True, stopwords=True)
DENSE = dict(model="e5-base", title=True)
HYBRID = dict(method="weighted", weights=[0.3, 0.7])   # [bm25, dense]

ALL = ["lead", "tfidf", "bm25", "dense", "hybrid"]


def main(split, methods):
    questions, passages, pools = load_split(split)
    runs, rows = {}, []

    def record(name, scored, seconds):
        runs[name] = scored
        save_scored_run(f"{RUNS_DIR}/{name}__{split}.jsonl", scored)
        r = evaluate(scored, questions, passages)
        rows.append({"method": name, **r, "seconds": round(seconds, 1)})
        print(f"{name:8s} {r}  {seconds:.1f}s", flush=True)

    if "lead" in methods:
        lead = {q: [(pid, 0.0) for pid in pids] for q, pids in lead_run(passages).items()}
        record("lead", lead, 0.0)
    for name, cfg in [("tfidf", TFIDF), ("bm25", BM25)]:
        if name in methods or (name == "bm25" and "hybrid" in methods):
            (scored, t) = timed(lambda: SparseRetriever(**cfg).fit(pools).retrieve(questions, pools))
            record(name, scored, t)
    if "dense" in methods or "hybrid" in methods:
        from src.retrieval.dense import DenseRetriever
        scored, t = timed(lambda: DenseRetriever(**DENSE).fit(pools, split).retrieve(questions, pools))
        record("dense", scored, t)
    if "hybrid" in methods:
        scored, t = timed(fuse, [runs["bm25"], runs["dense"]], pools, **HYBRID)
        record("hybrid", scored, t)

    out = Path(f"results/retrieval_{split}.csv")
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("--methods", nargs="+", default=ALL, choices=ALL)
    a = ap.parse_args()
    main(a.split, a.methods)
