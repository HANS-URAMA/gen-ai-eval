import os
import numpy as np
from google import genai
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def cosine_similarity(a, b):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)

    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def chunk_text(text, chunk_size=150):
    words = text.split()
    return [
        " ".join(words[i:i + chunk_size])
        for i in range(0, len(words), chunk_size)
    ]


def get_embedding(text: str):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return response.embeddings[0].values


def retrieve_context(query: str, top_k: int = 1):
    with open("data/knowledge_base.txt", "r", encoding="utf-8") as f:
        knowledge_base = f.read()

    chunks = chunk_text(knowledge_base)
    if not chunks:
        return ""

    chunk_embeddings = [get_embedding(chunk) for chunk in chunks]
    query_embedding = get_embedding(query)

    scored_chunks = []
    for chunk, emb in zip(chunks, chunk_embeddings):
        score = cosine_similarity(query_embedding, emb)
        scored_chunks.append((chunk, score))

    scored_chunks.sort(key=lambda x: x[1], reverse=True)
    top_chunks = [chunk for chunk, _ in scored_chunks[:top_k]]
    return "\n\n".join(top_chunks)