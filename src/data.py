"""Data loading and splits"""
import json
import random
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