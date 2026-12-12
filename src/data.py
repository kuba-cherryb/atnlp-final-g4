"""Data loading and splits"""
import json
import random
import statistics
from pathlib import Path
from src.utils import write_jsonl
from src.passages import make_passages
from src.eval import clean_aliases, get_ground_truths


VAL_SIZE = 7900
VAL500_SIZE = 500    # tuning sample
SEED = 2137          # polska gurom


def load_qa_json(path):
    """Questions of a TriviaQA qa/*.json file, in file order.
    In verified files, keep only verified questions (same as the official scorer)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    items = data["Data"]
    if data.get("VerifiedEval"):
        items = [d for d in items if d["QuestionPartOfVerifiedEval"]]
    return items


def question_record(d):
    """One question in our shared format."""
    pages, seen = [], set()
    for p in d["EntityPages"]:
        if p["Filename"] not in seen:          # guard against duplicate documents
            seen.add(p["Filename"])
            pages.append({"title": p["Title"], "filename": p["Filename"]})
    return {
        "question_id": d["QuestionId"],
        "question": d["Question"],
        "answer": d["Answer"]["Value"],
        "normalized_aliases": clean_aliases(get_ground_truths(d["Answer"])),
        "aliases": d["Answer"]["Aliases"],
        "entity_pages": pages,
    }


def make_splits(qa_dir):
    """Return {"val": [...], "val500": [...], "test": [...]} question records."""
    train = load_qa_json(f"{qa_dir}/wikipedia-train.json")
    val = [question_record(d) for d in train[:VAL_SIZE]]

    rng = random.Random(SEED)
    val500_ids = set(rng.sample([q["question_id"] for q in val], VAL500_SIZE))
    val500 = [q for q in val if q["question_id"] in val500_ids]   # keeps val order

    test = [question_record(d) for d in load_qa_json(f"{qa_dir}/verified-wikipedia-dev.json")]
    return {"val": val, "val500": val500, "test": test}


def build(triviaqa_dir, out_dir="data/processed", passage_splits=("val500", "test")):
    """Write {split}_questions.jsonl for every split, {split}_passages.jsonl for
    passage_splits, and results/data_stats.json. Returns the stats."""
    splits = make_splits(f"{triviaqa_dir}/qa")
    evidence_dir = f"{triviaqa_dir}/evidence/wikipedia"
    stats = []
    for name, questions in splits.items():
        write_jsonl(f"{out_dir}/{name}_questions.jsonl", questions)
        if name not in passage_splits:
            continue
        passages, per_q, no_gold = [], [], 0
        for q in questions:
            ps = make_passages(q, evidence_dir)
            passages.extend(ps)
            per_q.append(len(ps))
            no_gold += not any(p["has_answer"] for p in ps)
        write_jsonl(f"{out_dir}/{name}_passages.jsonl", passages)
        stats.append({
            "split": name,
            "questions": len(questions),
            "passages": len(passages),
            "passages_per_question_median": statistics.median(per_q),
            "passages_per_question_max": max(per_q),
            "no_gold_passage": no_gold,
            "pct_no_gold_passage": round(100 * no_gold / len(questions), 1),
        })
    stats = merge_stats("results/data_stats.json", stats)
    with open("results/data_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    return stats

def merge_stats(path, new):
    """Old stats from `path` for splits not rebuilt now, followed by the new ones."""
    old = []
    if Path(path).exists():
        with open(path) as f:
            old = json.load(f)
    rebuilt = {s["split"] for s in new}
    return [s for s in old if s["split"] not in rebuilt] + new


if __name__ == "__main__":
    import sys
    passage_splits = tuple(sys.argv[2:]) or ("val500", "test")
    for s in build(sys.argv[1], passage_splits=passage_splits):
        print(s)