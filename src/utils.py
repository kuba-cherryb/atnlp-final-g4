import json
from pathlib import Path


def write_jsonl(path, records):
    """One JSON object per line; creates the folder if needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_run(path):
    """Ranking file -> {question_id: [passage_id, ...]} best first."""
    return {r["question_id"]: [x["passage_id"] for x in r["ranked"]]
            for r in read_jsonl(path)}


def save_run(path, run):
    """{question_id: [passage_id, ...]} -> ranking file in the shared format."""
    write_jsonl(path, [
        {"question_id": q, "ranked": [{"passage_id": pid, "score": None} for pid in pids]}
        for q, pids in run.items()
    ])