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