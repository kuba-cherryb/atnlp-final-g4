"""results/rerank.csv: retriever x k -> Recall@k, reranking cost, and QA scores where available.

    python -m src.retrieval.rerank_table test

QA columns are filled from runs/generation/{model}__{condition}__{split}.jsonl when that file
exists (rag_hybrid / rag_rerank at k=5, rag_*-k1 / rag_*-k3 at smaller k), otherwise EM/F1 are
read from results/qa_{split}.csv. Scoring is done here, file by file: this script never
rewrites results/qa_{split}.csv.
"""
import argparse
import csv
from pathlib import Path

from src.eval import gold_passages, recall_at_k, score_generation_file
from src.retrieval.common import RUNS_DIR, load_split
from src.retrieval.rerank import load_run
from src.utils import read_jsonl

KS = (1, 3, 5)
DEFAULT_K = 5   # generate.py's default k for the rag_* conditions


def condition_name(retriever, k):
    base = f"rag_{retriever}"
    return base if k == DEFAULT_K else f"{base}-k{k}"


def rerank_ms(split):
    """ms/question of the saved reranker configuration, from rerank.py's recall table."""
    path = Path(f"results/rerank_{split}_recall.csv")
    if not path.exists():
        return ""
    rows = [r for r in csv.DictReader(open(path)) if r["retriever"] == "rerank"]
    return float(rows[-1]["ms_per_question"]) if rows else ""


def main(split, models):
    questions, passages, _ = load_split(split)
    qids = [q["question_id"] for q in questions]
    gold = gold_passages(passages)
    ms = {"hybrid": 0.0, "rerank": rerank_ms(split)}
    qa_path = Path(f"results/qa_{split}.csv")
    qa_table = {(r["model"], r["condition"]): r for r in csv.DictReader(open(qa_path))} if qa_path.exists() else {}

    rows = []
    for retriever in ("hybrid", "rerank"):
        run = {q: [pid for pid, _ in r] for q, r in load_run(f"{RUNS_DIR}/{retriever}__{split}.jsonl").items()}
        for k in KS:
            base = {"split": split, "retriever": retriever, "k": k,
                    "recall": recall_at_k(run, gold, qids, (k,))[f"R@{k}"],
                    "rerank_ms_per_question": ms[retriever]}
            for model in models:
                path = Path(f"runs/generation/{model}__{condition_name(retriever, k)}__{split}.jsonl")
                row = {**base, "model": model, "condition": condition_name(retriever, k),
                       "EM": "", "F1": "", "prompt_tokens": "", "gen_latency_s": ""}
                if not path.exists() and (model, row["condition"]) in qa_table:
                    # run made elsewhere (e.g. rag_hybrid at k=5): take its scores from results/qa_{split}.csv
                    row.update(EM=qa_table[model, row["condition"]]["EM"], F1=qa_table[model, row["condition"]]["F1"])
                elif path.exists():
                    gen = read_jsonl(path)
                    _, summary = score_generation_file(path, questions)
                    row.update(EM=summary["EM"], F1=summary["F1"],
                               prompt_tokens=round(sum(r["prompt_tokens"] for r in gen) / len(gen), 1),
                               gen_latency_s=round(sum(r["latency_s"] for r in gen) / len(gen), 3))
                rows.append(row)

    out = Path("results/rerank.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print(f"-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", nargs="?", default="test")
    ap.add_argument("--models", nargs="+", default=["qwen25-7b"])
    a = ap.parse_args()
    main(a.split, a.models)
