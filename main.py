from rag.retriever import retrieve_context
from llm.generator import generate_answer
from evaluation.evaluator import evaluate_answer

def run():
    query = "What is artificial intelligence?"

    context = retrieve_context(query)
    answer = generate_answer(query, context)
    results = evaluate_answer(answer, context)

    print("=== QUERY ===")
    print(query)
    print("\n=== RETRIEVED CONTEXT ===")
    print(context)
    print("\n=== GENERATED ANSWER ===")
    print(answer)
    print("\n=== EVALUATION ===")
    print(results)

if __name__ == "__main__":
    run()