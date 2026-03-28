import os
from typing import Iterable

from google import genai
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

DEFAULT_MODELS = (
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash",
)


def _candidate_models() -> Iterable[str]:
    configured = os.getenv("GEMINI_MODELS", "").strip()
    if configured:
        return [model.strip() for model in configured.split(",") if model.strip()]

    single_model = os.getenv("GEMINI_MODEL", "").strip()
    if single_model:
        return [single_model]

    return DEFAULT_MODELS


def _is_retryable_model_error(exc: Exception) -> bool:
    message = str(exc)
    retry_markers = (
        "RESOURCE_EXHAUSTED",
        "quota",
        "rate limit",
        "429",
        "404",
        "not found",
        "not supported",
    )
    normalized = message.lower()
    return any(marker.lower() in normalized for marker in retry_markers)


def generate_answer(query: str, context: str) -> str:
    prompt = f"""
You are answering questions using ONLY the provided context.

Context:
{context}

Question:
{query}

Rules:
- Answer clearly and briefly.
- If the answer is not supported by the context, say:
  "I cannot answer that from the provided context."
"""
    last_error = None

    for model_name in _candidate_models():
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            return response.text if response.text else ""
        except Exception as exc:
            last_error = exc
            if _is_retryable_model_error(exc):
                continue
            raise

    raise RuntimeError(
        "All configured Gemini models failed. "
        "Set GEMINI_MODEL or GEMINI_MODELS to a working model."
    ) from last_error
