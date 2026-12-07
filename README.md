# RAG for open-domain QA on TriviaQA

Final project for *Advanced Techniques in Natural Language Processing* — Kuba, Zuza, Dorien.

We build and evaluate a Retrieval-Augmented Generation (RAG) system for open-domain question
answering on **TriviaQA** (Joshi et al., 2017), Wikipedia domain. Given a question and the
Wikipedia documents linked to it, a **retriever** ranks short passages from those documents and a
**generator** (an LLM) answers the question from the top-ranked passages.

We evaluate the two parts separately and against two baselines:

- **Retriever:** Recall@k, the share of questions with at least one answer-bearing passage in the top k.
- **Generator:** Exact Match and F1 with the official TriviaQA scoring functions.
- **Closed-book baseline:** the LLM answers without any passages.
- **Oracle baseline:** the LLM gets a passage known to contain the answer (upper bound for retrieval).

## Data and splits

TriviaQA RC v1.0, read from the original files (`qa/*.json`, `evidence/wikipedia/`), not from Hugging Face.

| Split | Definition | Questions |
|---|---|---|
| `val` | first 7,900 questions of `wikipedia-train.json`, in file order (required by the assignment) | 7,900 |
| `val500` | random sample of `val`, seed 42 — for tuning prompts, chunking and k | 500 |
| `test` | `verified-wikipedia-dev.json`, only questions with `QuestionPartOfVerifiedEval` (as the official scorer does) | 297 |

The test set is used only for final numbers.

**Correct answers** for a question are the official ground truths: `NormalizedAliases` plus the
normalised `HumanAnswers` (present in the verified test set), cleaned of empty strings and duplicates.

## Design

- **Per-question retrieval.** Each question's candidate pool is the passages of its own evidence
  documents (usually 1–2 articles), not all of Wikipedia.
- **Passages.** Each document is split into windows of 150 words with 30 words of overlap
  (fixed-size word passages as in DPR; our sizes). `passage_id = "{filename}#{index}"`.
- **Title kept separate.** `text` is the passage body; the article title is in `doc_title`.
  Retrievers and prompts may use both.
- **Answer-bearing passages.** `has_answer` is true if any correct answer appears in the passage
  **body** as whole words, after the official normalisation. Checking the body only stops a
  document titled with the answer from making all of its passages count as gold.

## Repository layout

```
src/eval.py        official scoring functions, answer matching, Recall@k, oracle, EM/F1   (Kuba)
src/data.py        loading, splits, writing the shared files                              (Kuba)
src/passages.py    chunking and has_answer                                                (Kuba)
src/utils.py       JSONL read/write, ranking-file load/save                               (Kuba)
src/retrieval/     BM25, dense, hybrid, reranker                                          (Zuza)
src/generation/    prompts, LLM runs, LLM-as-a-judge                                      (Dorien)
results/           small result tables (tracked in git)
notebooks/ poster/ report/ annotations/
```

Large files (`data/`, `runs/`) are not in git; they are in the team's shared Drive folder.

## How to run

Requires Python 3.9+. The data and evaluation code use only the standard library.
Run everything from the repository root.

```bash
# 1. Build the shared files (dataset folder next to the repo)
python3 -m src.data ../triviaqa-rc
```

```python
# 2. Evaluate a retrieval run
from src.utils import read_jsonl, load_run
from src.eval import gold_passages, recall_at_k
ps = read_jsonl("data/processed/test_passages.jsonl")
qs = [q["question_id"] for q in read_jsonl("data/processed/test_questions.jsonl")]
print(recall_at_k(load_run("runs/retrieval/bm25__test.jsonl"), gold_passages(ps), qs))

# 3. Write oracle passages (same format as a retrieval run)
from src.eval import write_oracle
write_oracle("test")

# 4. Score all generation runs of a split -> runs/scores/ and results/qa_test.csv
from src.eval import score_all
score_all("test")                       # missing answers count as 0
score_all("test", only_answered=True)   # for partial runs
```

## File formats

```
data/processed/{split}_questions.jsonl
  {"question_id", "question", "answer", "normalized_aliases", "aliases", "entity_pages": [{"title", "filename"}]}
data/processed/{split}_passages.jsonl
  {"passage_id", "question_id", "doc_title", "text", "has_answer"}
runs/retrieval/{method}__{split}.jsonl
  {"question_id", "ranked": [{"passage_id", "score"}, ...]}          best first
runs/generation/{model}__{condition}__{split}.jsonl
  {"question_id", "model", "condition", "k", "answer", "prompt_tokens", "latency_s"}
runs/scores/{model}__{condition}__{split}.jsonl
  {"question_id", "answer", "em", "f1"}
```

`condition` ∈ `closed_book`, `oracle`, `rag_bm25`, `rag_dense`, `rag_hybrid`, `rag_rerank`.
Names must not contain `__`.

## Progress

| Status | Item |
|---|---|
| ✅ | Repository, splits, passages, shared files |
| ✅ | Evaluation code: answer matching, Recall@k (+ lead/random baselines), oracle passages, EM/F1 |
| ⏳ | End-to-end check on 50 questions (Thu 3 Dec) |
| ✅ | BM25, TF-IDF, dense and hybrid retrieval, Recall@1/5/10 (Sun 6 Dec) |
| ✅ | Closed-book / oracle / RAG for 2 models on the test set (Sun 6 Dec) |
| ⬜ | Analysis: retrieved × correct, helps/hurts vs. closed-book |
| ⬜ | Poster (Thu 10 Dec) |
| ⬜ | Extensions: reranker, LLM-as-a-judge |
| ⬜ | Report and final code (Fri 18 Dec) |

### Data statistics

| Split | Questions | Passages | Passages / question (median, max) | Questions with no answer-bearing passage |
|---|---|---|---|---|
| val500 | 500 | 33,383 | 51, 485 | 1 (0.2%) |
| test | 297 | 23,220 | 65, 273 | 0 |

### Reference retrieval baselines (test)

| Method | R@1 | R@5 | R@10 | R@20 | R@50 |
|---|---|---|---|---|---|
| Lead (document order) | 57.9 | 77.8 | 83.8 | 89.2 | 96.0 |
| Random (seed 42) | 27.9 | 64.3 | 79.5 | 91.9 | 98.7 |

### Retrieval results (test)

Configurations chosen on `val500` only (all variants: `results/retrieval_val500_tuning.csv`);
the test set was run once with the final configurations.

| Method | R@1 | R@5 | R@10 | R@20 | R@50 |
|---|---|---|---|---|---|
| Lead (document order) | 57.9 | 77.8 | 83.8 | 89.2 | 96.0 |
| TF-IDF (stemmed, no stopwords, pool IDF) | 73.1 | 96.0 | 98.7 | 99.7 | 100.0 |
| BM25 (k1=1.2, b=0.75, split IDF, title + body) | 74.1 | 95.6 | 99.0 | 99.7 | 100.0 |
| Dense, `intfloat/e5-base-v2` (title + body) | 81.5 | 97.6 | 99.0 | 100.0 | 100.0 |
| **Hybrid: 0.3 · BM25 + 0.7 · dense** (min-max normalised scores) | **82.5** | **97.6** | **99.3** | **100.0** | **100.0** |

On `val500`, dense models rank e5-base (R@1 78.2) > bge-small (74.0) > DPR (71.4) > MiniLM (70.0);
weighted fusion beats reciprocal rank fusion. Reproduce with `python -m src.retrieval.run test`
(needs `pip install -r requirements.txt`).

## Acknowledgements

The functions `normalize_answer`, `f1_score`, `exact_match_score`, `metric_max_over_ground_truths`
and `get_ground_truths` in `src/eval.py` are copied from the official TriviaQA evaluation script
(github.com/mandarjoshi90/triviaqa, Apache-2.0).

<!-- Edit to match the course's policy on AI tools: -->
Parts of the code were developed with the help of an AI assistant (Claude) and reviewed by the team.



## Full test run results
| **Model** | **Condition** | **EM** | **F1** |  
|---|---|---|---
| *qwen25-7b* | closed book | 56.2 | 61.8 |  
| | oracle | 82.2 | 86.3  |  
| | rag bm25 | 85.9 | 90.0 |
| | rag dense | 84.2 | 90.1 |  
| | rag hybrid | 85.9 | 91.1 |  
| *llama31-8b* | closed book | 72.7 | 78.4 |
| | oracle | 84.2 | 88.4 |
| | rag bm25 | 80.1 | 84.6 |
| | rag dense | 80.5 | 85.9 |
| | rag hybrid | 79.8 | 85.4 |


