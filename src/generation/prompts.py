def prompt_template(question, passages=None):
    prompt = (
        "Answer the question with only the answer itself (a name, place, date or short phrase), not a full sentence. If you are not sure, give your best guess.\n\n"
        f"Question: {question}\n"
    )
    if passages:
        formatted = []
        for p in passages:
            formatted.append(f"{p['doc_title']}: {p['text']}")
        prompt += "\nContext:\n" + "\n\n".join(formatted) + "\n"
    prompt += "\nAnswer:"
    return prompt

def clean_answer(text:str) -> str:
    if not text:
        return ""
    lines = [line.strip() for line in text.strip().splitlines()]
    if not lines:
        return ""
    answer = lines[0]
    
    if len(answer) >= 2 and answer[0] == answer[-1] and answer[0] in {'"', "'"}:
        answer = answer[1:-1].strip()
        
    answer= answer.rstrip(" .")
    
    return answer

def judge_prompt(question, gold_answers, answer):
    """Same prompt for every model and condition"""
    gold = "; ".join(gold_answers)
    return (
        "You are grading answers to trivia questions.\n"
        "Decide if the model answer is correct, using the gold answers.\n\n"
        f"Question: {question}\n"
        f"Gold answers (any of these is correct): {gold}\n"
        f"Model answer: {answer}\n\n"
        "The model answer is CORRECT if it gives the same answer as one of the gold answers, "
        "even if it is worded differently or has extra words around it. "
        "It is INCORRECT if it gives a different answer, is too vague, or gives several conflicting answers.\n"
        "Reply with exactly one word: CORRECT or INCORRECT."
    )
    
def parse_verdict(raw):
    """1 = correct, 0 = incorrect, None = could not be parsed."""
    text = raw.strip().upper()
    if text.startswith("INCORRECT"):   # check this first: "INCORRECT" contains "CORRECT"
        return 0
    if text.startswith("CORRECT"):
        return 1
    return None