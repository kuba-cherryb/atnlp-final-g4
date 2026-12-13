import re
import csv
import string
import random
from pathlib import Path
from collections import Counter
from src.utils import read_jsonl, save_run, write_jsonl, load_run


# --- Copied verbatim from evaluation/triviaqa_evaluation.py,
# --- github.com/mandarjoshi90/triviaqa (Apache-2.0). Do not edit.

def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def handle_punc(text):
        exclude = set(string.punctuation + "".join([u"‘", u"’", u"´", u"`"]))
        return ''.join(ch if ch not in exclude else ' ' for ch in text)

    def lower(text):
        return text.lower()

    def replace_underscore(text):
        return text.replace('_', ' ')

    return white_space_fix(remove_articles(handle_punc(lower(replace_underscore(s))))).strip()


def f1_score(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def exact_match_score(prediction, ground_truth):
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def metric_max_over_ground_truths(metric_fn, prediction, ground_truths):
    scores_for_ground_truths = []
    for ground_truth in ground_truths:
        score = metric_fn(prediction, ground_truth)
        scores_for_ground_truths.append(score)
    return max(scores_for_ground_truths)


def get_ground_truths(answer):
    return answer['NormalizedAliases'] + [normalize_answer(ans) for ans in answer.get('HumanAnswers', [])]


# --- end of official code

### Answer matching

def clean_aliases(aliases):
    """Normalise, drop empty strings, remove duplicates (keeps order)."""
    seen, out = set(), []
    for a in aliases:
        n = normalize_answer(a)
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return out


def contains_answer(text, aliases):
    """True if any alias appears in `text` as whole words, after normalisation.
    `aliases` must come from clean_aliases()."""
    padded = f" {normalize_answer(text)} "
    return any(f" {a} " in padded for a in aliases)


### Retrieval evaluation  

def gold_passages(passages):
    """{question_id: set of passage_ids whose body contains the answer}"""
    gold = {}
    for p in passages:
        gold.setdefault(p["question_id"], set())
        if p["has_answer"]:
            gold[p["question_id"]].add(p["passage_id"])
    return gold


def recall_at_k(run, gold, question_ids, ks=(1, 5, 10, 20, 50)):
    """% of questions with at least one gold passage in the top k.
    run: {question_id: [passage_id, ...]} best first; missing questions count as misses."""
    out = {}
    for k in ks:
        hits = sum(
            any(pid in gold.get(q, set()) for pid in run.get(q, [])[:k])
            for q in question_ids
        )
        out[f"R@{k}"] = round(100 * hits / len(question_ids), 1)
    return out


def lead_run(passages):
    """Passages in document order: a no-retrieval baseline."""
    run = {}
    for p in passages:
        run.setdefault(p["question_id"], []).append(p["passage_id"])
    return run


def random_run(passages, seed=42):
    """Passages in random order: the floor any retriever must beat."""
    rng = random.Random(seed)
    run = lead_run(passages)
    for pids in run.values():
        rng.shuffle(pids)
    return run

def oracle_run(passages, k=1):
    """First k answer-bearing passages per question, in document order.
    Questions with none are left out (the oracle is undefined there)."""
    run = {}
    for p in passages:
        if p["has_answer"]:
            pids = run.setdefault(p["question_id"], [])
            if len(pids) < k:
                pids.append(p["passage_id"])
    return run


def write_oracle(split, k=1, data_dir="data/processed", runs_dir="runs/retrieval"):
    """Write runs/retrieval/oracle__{split}.jsonl (or oracle{k}__ for k > 1)."""
    run = oracle_run(read_jsonl(f"{data_dir}/{split}_passages.jsonl"), k)
    name = "oracle" if k == 1 else f"oracle{k}"
    save_run(f"{runs_dir}/{name}__{split}.jsonl", run)
    return run

### QA evaluation 

def score_answers(answers, questions):
    """Per-question EM/F1 with the official functions.
    answers: {question_id: answer}. Missing answers score 0."""
    rows = []
    for q in questions:
        pred = answers.get(q["question_id"])
        if pred is None:
            em, f1 = 0.0, 0.0
        else:
            gts = q["normalized_aliases"]
            em = float(metric_max_over_ground_truths(exact_match_score, pred, gts))
            f1 = metric_max_over_ground_truths(f1_score, pred, gts)
        rows.append({"question_id": q["question_id"], "answer": pred, "em": em, "f1": f1})
    return rows


def score_generation_file(path, questions, only_answered=False):
    answers = {r["question_id"]: r["answer"] for r in read_jsonl(path)}
    if only_answered:
        questions = [q for q in questions if q["question_id"] in answers]
    rows = score_answers(answers, questions)
    summary = {
        **summarize(rows),
        "answered": sum(r["answer"] is not None for r in rows),
        "questions": len(rows),
    }
    return rows, summary

def summarize(rows):
    """EM and F1 in % over a list of per-question score rows."""
    n = len(rows)
    return {
        "EM": round(100 * sum(r["em"] for r in rows) / n, 1),
        "F1": round(100 * sum(r["f1"] for r in rows) / n, 1),
    }


def answerable_ids(split, data_dir="data/processed"):
    """IDs of the questions with at least one answer-bearing passage."""
    gold = gold_passages(read_jsonl(f"{data_dir}/{split}_passages.jsonl"))
    return {q for q, pids in gold.items() if pids}

def score_all(split, only_answered=False, data_dir="data/processed", runs_dir="runs"):
    """Score every runs/generation/{model}__{condition}__{split}.jsonl.
    Writes per-question scores to runs/scores/ and the table to results/qa_{split}.csv."""
    questions = read_jsonl(f"{data_dir}/{split}_questions.jsonl")
    answerable = answerable_ids(split, data_dir)
    table = []
    for path in sorted(Path(f"{runs_dir}/generation").glob(f"*__{split}.jsonl")):
        model, condition, _ = path.stem.split("__")
        rows, summary = score_generation_file(path, questions, only_answered)
        write_jsonl(f"{runs_dir}/scores/{path.name}", rows)
        ans_rows = [r for r in rows if r["question_id"] in answerable]
        ans = summarize(ans_rows)
        table.append({"model": model, "condition": condition, **summary,
                      "EM_answerable": ans["EM"], "F1_answerable": ans["F1"],
                      "answerable": len(ans_rows)})
    with open(f"results/qa_{split}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "condition", "EM", "F1", "answered", "questions",
                                          "EM_answerable", "F1_answerable", "answerable"])
        w.writeheader()
        w.writerows(table)
    return table


### Retrieval / Generator Analysis


# confusion matrix, hehe
def retrieval_vs_qa(run, gold, scores, k=5):
    """2x2 of 'answer in the top-k passages' x 'answered correctly (EM)'.
    run: {question_id: [passage_id, ...]}, gold: from gold_passages(),
    scores: {question_id: em}. Returns {cell: [question_id, ...]}."""
    cells = {"retrieved_correct": [], "retrieved_wrong": [],
             "missed_correct": [], "missed_wrong": []}
    for q, em in scores.items():
        hit = any(pid in gold.get(q, set()) for pid in run.get(q, [])[:k])
        cell = ("retrieved" if hit else "missed") + ("_correct" if em == 1 else "_wrong")
        cells[cell].append(q)
    return cells


def write_retrieval_vs_qa(split, k=5, models=("llama31-8b", "qwen25-7b"),
                          methods=("bm25", "dense", "hybrid"),
                          data_dir="data/processed", runs_dir="runs"):
    """Counts of retrieval_vs_qa for every model x retriever -> results/retrieval_vs_qa_{split}.csv"""
    gold = gold_passages(read_jsonl(f"{data_dir}/{split}_passages.jsonl"))
    table = []
    for model in models:
        for method in methods:
            run = load_run(f"{runs_dir}/retrieval/{method}__{split}.jsonl")
            scores = {r["question_id"]: r["em"]
                      for r in read_jsonl(f"{runs_dir}/scores/{model}__rag_{method}__{split}.jsonl")}
            cells = retrieval_vs_qa(run, gold, scores, k)
            table.append({"model": model, "retriever": method, "k": k,
                          **{c: len(qs) for c, qs in cells.items()}})
    with open(f"results/retrieval_vs_qa_{split}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    return table


def load_em(path):
    """Per-question score file -> {question_id: em}"""
    return {r["question_id"]: r["em"] for r in read_jsonl(path)}

def compare_conditions(base, other):
    """Per-question comparison of two conditions by EM.
    base, other: {question_id: em}, e.g. closed-book vs. RAG. Returns {group: [question_id, ...]}."""
    groups = {"helps": [], "hurts": [], "both_correct": [], "both_wrong": []}
    for q, em in base.items():
        b, o = em == 1, other.get(q, 0) == 1
        if o and not b:
            groups["helps"].append(q)
        elif b and not o:
            groups["hurts"].append(q)
        elif b:
            groups["both_correct"].append(q)
        else:
            groups["both_wrong"].append(q)
    return groups

def write_helps_hurts(split, models=("llama31-8b", "qwen25-7b"),
                      conditions=("oracle", "rag_bm25", "rag_dense", "rag_hybrid"), runs_dir="runs"):
    """compare_conditions(closed_book, condition) for every model -> results/helps_hurts_{split}.csv"""
    table = []
    for model in models:
        base = load_em(f"{runs_dir}/scores/{model}__closed_book__{split}.jsonl")
        for cond in conditions:
            other = load_em(f"{runs_dir}/scores/{model}__{cond}__{split}.jsonl")
            groups = compare_conditions(base, other)
            table.append({"model": model, "condition": cond,
                          **{g: len(qs) for g, qs in groups.items()}})
    with open(f"results/helps_hurts_{split}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    return table

def write_examples(split, model, method="hybrid", n=10, k=5, seed=42,
                   data_dir="data/processed", runs_dir="runs"):
    """Up to n random questions per analysis group for one model, to pick
    qualitative examples from -> results/examples_{model}_{method}_{split}.csv"""
    questions = {q["question_id"]: q for q in read_jsonl(f"{data_dir}/{split}_questions.jsonl")}
    gold = gold_passages(read_jsonl(f"{data_dir}/{split}_passages.jsonl"))
    run = load_run(f"{runs_dir}/retrieval/{method}__{split}.jsonl")
    cb, rag, orc = ({r["question_id"]: r for r in read_jsonl(f"{runs_dir}/scores/{model}__{c}__{split}.jsonl")}
                    for c in ("closed_book", f"rag_{method}", "oracle"))

    groups = compare_conditions({q: r["em"] for q, r in cb.items()},
                                {q: r["em"] for q, r in rag.items()})
    rvq = retrieval_vs_qa(run, gold, {q: r["em"] for q, r in rag.items()}, k)
    groups["retrieved_wrong"] = rvq["retrieved_wrong"]
    groups["missed_correct"] = rvq["missed_correct"]

    rng = random.Random(seed)
    rows = []
    for group in ("helps", "hurts", "both_wrong", "retrieved_wrong", "missed_correct"):
        for q in rng.sample(groups[group], min(n, len(groups[group]))):
            rows.append({
                "group": group,
                "question_id": q,
                "question": questions[q]["question"],
                "gold": questions[q]["answer"],
                "accepted": " | ".join(questions[q]["normalized_aliases"][:5]),
                "closed_book": cb[q]["answer"],
                "rag": rag[q]["answer"],
                "oracle": orc[q]["answer"],
                "rag_f1": round(rag[q]["f1"], 2),
                f"answer_in_top{k}": any(pid in gold.get(q, set()) for pid in run.get(q, [])[:k]),
            })
    path = f"results/examples_{model}_{method}_{split}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows