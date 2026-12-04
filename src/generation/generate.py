from src.utils import read_jsonl, load_run

questions = read_jsonl("data/processed/val500_questions.jsonl")
passages = {(p["question_id"], p["passage_id"]): p
            for p in read_jsonl("data/processed/val500_passages.jsonl")}
