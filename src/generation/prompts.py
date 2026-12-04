def prompt_template(question, passages=None):
    prompt = (
        "Answer the question in short.\n\n"
        f"Question: {question}\n"
    )
    if passages:
        formatted = []
        for p in passages:
            formatted.append(f"{p['doc_title']}: {p['text']}")
        prompt += "\nContext:\n" + "\n\n".join(formatted) + "\n"
    prompt += "\nAnswer:"
    return prompt