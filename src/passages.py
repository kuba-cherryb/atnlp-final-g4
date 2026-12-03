"""Passage chunking (and chun-queen)."""
from src.eval import contains_answer

# passage parameters - WINDOW words that overlap by OVERLAP words
WINDOW = 150 
OVERLAP = 30    

def chunk_words(text, window=WINDOW, overlap=OVERLAP):
    """Overlapping word windows; the last one ends at the last word."""
    words = text.split()
    if not words:
        return []
    stride = window - overlap
    chunks, start = [], 0
    while True:
        chunks.append(" ".join(words[start:start + window]))
        if start + window >= len(words):
            break
        start += stride
    return chunks


def make_passages(question, evidence_dir, window=WINDOW, overlap=OVERLAP):
    """All passages of one question's documents, in document order."""
    passages = []
    for page in question["entity_pages"]:
        with open(f"{evidence_dir}/{page['filename']}", encoding="utf-8") as f:
            text = f.read()
        for i, chunk in enumerate(chunk_words(text, window, overlap)):
            passages.append({
                "passage_id": f"{page['filename']}#{i}",
                "question_id": question["question_id"],
                "doc_title": page["title"],
                "text": chunk,
                "has_answer": contains_answer(chunk, question["normalized_aliases"]),
            })
    return passages