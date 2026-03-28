def evaluate_answer(answer: str, context: str):
    hallucination_flag = 0
    if "I cannot answer that from the provided context." in answer:
        hallucination_flag = 0

    relevance_score = 1 if len(answer.strip()) > 20 else 0

    return {
        "relevance_score": relevance_score,
        "answer_length": len(answer),
        "possible_hallucination": hallucination_flag
    }