"""Sample of system answers for humans to label, to validate the LLM judge."""
import csv
import random

from src.data import SEED
from src.utils import read_jsonl

MODELS = ("llama31-8b", "qwen25-7b")
CONDITIONS = ("closed_book", "oracle", "rag_bm25", "rag_dense", "rag_hybrid")
PER_CELL = 15        # rows per model x condition -> 10 cells x 15 = 150
WRONG_PER_CELL = 9   # of which EM = 0 (where judge and scorer can disagree)
COLUMNS = ["question_id", "model", "condition", "question", "gold_aliases",
           "answer", "human_label", "annotator"]


def pick_cell(scores, rng):
    """PER_CELL score rows: WRONG_PER_CELL with EM = 0, the rest EM = 1.
    If a cell has too few EM = 0 rows, fill up with EM = 1."""
    wrong = [r for r in scores if r["em"] == 0]
    right = [r for r in scores if r["em"] == 1]
    n_wrong = min(WRONG_PER_CELL, len(wrong))
    return rng.sample(wrong, n_wrong) + rng.sample(right, PER_CELL - n_wrong)


def draw_judge_sample(split="test", out="annotations/judge_sample.csv",
                      data_dir="data/processed", runs_dir="runs"):
    """Write the (unlabelled) annotation sheet. EM is left out on purpose."""
    questions = {q["question_id"]: q for q in read_jsonl(f"{data_dir}/{split}_questions.jsonl")}
    rng = random.Random(SEED)
    rows = []
    for model in MODELS:
        for cond in CONDITIONS:
            scores = read_jsonl(f"{runs_dir}/scores/{model}__{cond}__{split}.jsonl")
            picked = pick_cell(scores, rng)
            n_wrong = sum(r["em"] == 0 for r in scores)
            print(f"{model:11s} {cond:12s} EM=0 in cell: {n_wrong:3d}  sampled: "
                  f"{sum(r['em'] == 0 for r in picked)}")
            for r in picked:
                q = questions[r["question_id"]]
                rows.append({
                    "question_id": q["question_id"],
                    "model": model,
                    "condition": cond,
                    "question": q["question"],
                    "gold_aliases": " | ".join([q["answer"]] + q["normalized_aliases"]),
                    "answer": r["answer"],
                    "human_label": "",
                    "annotator": "",
                })
    rng.shuffle(rows)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out}")
    return rows

def make_second_sheet(n=30, src="annotations/judge_sample.csv",
                      out="annotations/judge_sample_second.csv"):
    """The first n rows of the main sheet with empty labels, for a blind second annotator."""
    with open(src, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[:n]
    for r in rows:
        r["human_label"], r["annotator"] = "", ""
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    draw_judge_sample()

    