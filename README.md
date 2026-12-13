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
- **Oracle baseline:** the LLM gets one passage known to contain the answer (the first answer-bearing passage).

## Data and splits

TriviaQA RC v1.0, read from the original files (`qa/*.json`, `evidence/wikipedia/`), not from Hugging Face.

| Split | Definition | Questions |
|---|---|---|
| `val` | first 7,900 questions of `wikipedia-train.json`, in file order (required by the assignment) | 7,900 |
| `val500` | random sample of `val`, seed 2137 — for tuning prompts, chunking and k | 500 |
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
python3 -m src.data ../triviaqa-rc            # questions for all splits, passages for val500 + test
python3 -m src.data ../triviaqa-rc val        # passages for the full validation set (~550 MB)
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

# results/qa_{split}.csv also reports EM/F1 on the answerable subset
# (questions with at least one answer-bearing passage)
```
```bash
# 5. Draw the annotation sample for the LLM judge -> annotations/judge_sample.csv
python3 -m src.annotation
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
annotations/judge_sample.csv
  question_id, model, condition, question, gold_aliases, answer, human_label, annotator
```

`condition` ∈ `closed_book`, `oracle`, `rag_bm25`, `rag_dense`, `rag_hybrid`, `rag_rerank`.
Names must not contain `__`.

## Progress

| Status | Item |
|---|---|
| ✅ | Repository, splits, passages, shared files |
| ✅ | Evaluation code: answer matching, Recall@k (+ lead/random baselines), oracle passages, EM/F1 |
| ✅ | BM25, TF-IDF, dense and hybrid retrieval, Recall@1/5/10 |
| ✅ | Closed-book / oracle / RAG for 2 models on the test set |
| ✅ | Analysis: retrieved × correct, helps/hurts vs. closed-book |
| ✅ | Poster (Thu 10 Dec) |
| ✅ | Human annotations for the LLM judge (150 rows) |
| ⏳ | Full validation run: Qwen, closed-book + hybrid RAG on 7,900 questions |
| ⏳ | Extensions: reranker, LLM-as-a-judge |
| ⬜ | Report and final code (Fri 18 Dec) |

### Data statistics

| Split | Questions | Passages | Passages / question (median, max) | Questions with no answer-bearing passage |
|---|---|---|---|---|
| val | 7,900 | 536,975 | 52, 729 | 64 (0.8%) |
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

### QA results on test dataset

From `results/qa_test.csv`. All 297 test questions have an answer-bearing passage,
so the answerable-subset columns equal these.


| model | condition | EM | F1 |
|---|---|---|---|
| llama31-8b | closed_book | 72.7 | 78.4 |
| llama31-8b | oracle | 84.2 | 88.4 |
| llama31-8b | rag_bm25 | 80.1 | 84.6 |
| llama31-8b | rag_dense | 80.5 | 85.9 |
| llama31-8b | rag_hybrid | 79.8 | 85.4 |
| qwen25-7b | closed_book | 56.2 | 61.8 |
| qwen25-7b | oracle | 82.2 | 86.3 |
| qwen25-7b | rag_bm25 | 85.9 | 90.0 |
| qwen25-7b | rag_dense | 84.2 | 90.1 |
| qwen25-7b | rag_hybrid | 85.9 | 91.1 |

### Retrieval vs Answer

Answer in the top-5 passages × answered correctly (`results/retrieval_vs_qa_test.csv`):


| model | retriever | k | retrieved_correct | retrieved_wrong | missed_correct | missed_wrong |
|---|---|---|---|---|---|---|
| llama31-8b | bm25 | 5 | 230 | 54 | 8 | 5 |
| llama31-8b | dense | 5 | 235 | 55 | 4 | 3 |
| llama31-8b | hybrid | 5 | 233 | 57 | 4 | 3 |
| qwen25-7b | bm25 | 5 | 250 | 34 | 5 | 8 |
| qwen25-7b | dense | 5 | 247 | 43 | 3 | 4 |
| qwen25-7b | hybrid | 5 | 252 | 38 | 3 | 4 |

RAG and oracle vs. closed-book, per question (`results/helps_hurts_test.csv`):

| model | condition | helps | hurts | both_correct | both_wrong |
|---|---|---|---|---|---|
| llama31-8b | oracle | 51 | 17 | 199 | 30 |
| llama31-8b | rag_bm25 | 55 | 33 | 183 | 26 |
| llama31-8b | rag_dense | 55 | 32 | 184 | 26 |
| llama31-8b | rag_hybrid | 55 | 34 | 182 | 26 |
| qwen25-7b | oracle | 91 | 14 | 153 | 39 |
| qwen25-7b | rag_bm25 | 101 | 13 | 154 | 29 |
| qwen25-7b | rag_dense | 100 | 17 | 150 | 30 |
| qwen25-7b | rag_hybrid | 104 | 16 | 151 | 26 |

### Full-dataset validation run (7900 questions)

Qwen2.5-7B, closed-book and hybrid RAG (k = 5) on the whole validation set, with the same
configuration as on test. Validation labels are not human-verified, so they are noisier than test.
64 questions (0.8%) have no answer-bearing passage; `*_answerable` columns exclude them.

Retrieval (`results/retrieval_val.csv`):

| method | R@1 | R@5 | R@10 | R@20 | R@50 |
|---|---|---|---|---|---|
| bm25 | 64.0 | 87.4 | 92.7 | 96.1 | 98.7 |
| dense | 75.6 | 92.9 | 95.8 | 97.6 | 98.9 |
| hybrid | 75.6 | 92.7 | 95.7 | 97.6 | 98.9 |

QA (`results/qa_val.csv`):

| model | condition | EM | F1 | EM_answerable | F1_answerable |
|---|---|---|---|---|---|
| qwen25-7b | closed_book | 53.5 | 58.5 | 53.7 | 58.6 |
| qwen25-7b | rag_hybrid | 75.9 | 81.2 | 76.3 | 81.5 |

Analysis (`results/retrieval_vs_qa_val.csv`, `results/helps_hurts_val.csv`):

| model | retriever | k | retrieved_correct | retrieved_wrong | missed_correct | missed_wrong |
|---|---|---|---|---|---|---|
| qwen25-7b | hybrid | 5 | 5853 | 1470 | 143 | 434 |


| model | condition | helps | hurts | both_correct | both_wrong |
|---|---|---|---|---|---|
| qwen25-7b | rag_hybrid | 2260 | 493 | 3736 | 1411 |

RAG generation was ran in two Kaggle sessions since we got an memory error :P 
Batch size was set to 8 for the first 3,088 questions, then 4. Outputs were resumed by question ID.

## Acknowledgements

The functions `normalize_answer`, `f1_score`, `exact_match_score`, `metric_max_over_ground_truths`
and `get_ground_truths` in `src/eval.py` are copied from the official TriviaQA evaluation script
(github.com/mandarjoshi90/triviaqa, Apache-2.0).

## LLM assistance during project development
Parts of the code were developed with the help of an AI assistants, however reviewed and understood by the team.
