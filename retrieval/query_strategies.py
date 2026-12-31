import json
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Dict, List, Optional
from core.config import settings


def _call_gemini(api_key: str, model: str, system_prompt: str, user_prompt: str, temperature: float) -> Optional[str]:
    body = json.dumps({
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": 256},
    }).encode("utf-8")
    request = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=body,
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=4.5) as response:
        result = json.loads(response.read().decode("utf-8"))
    parts = result.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    return "".join(part.get("text", "") for part in parts).strip() or None


def _call_openai_compatible(provider: str, api_key: str, model: str, system_prompt: str, user_prompt: str, temperature: float) -> Optional[str]:
    if provider == "groq":
        from groq import Groq
        client = Groq(api_key=api_key, timeout=4.5)
    else:
        from openai import OpenAI
        client = OpenAI(api_key=api_key, timeout=4.5)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=256,
    )
    return (response.choices[0].message.content or "").strip() or None


def _chat_completion(system_prompt: str, user_prompt: str, temperature: float = 0.2) -> Optional[str]:
    """Race configured providers and return the first successful answer."""
    calls = []
    if settings.GEMINI_API_KEY:
        calls.append(("gemini", _call_gemini, settings.GEMINI_API_KEY, settings.GEMINI_MODEL))
    if settings.GROQ_API_KEY:
        calls.append(("groq", _call_openai_compatible, settings.GROQ_API_KEY, settings.GROQ_MODEL))
    if settings.OPENAI_API_KEY:
        calls.append(("openai", _call_openai_compatible, settings.OPENAI_API_KEY, settings.OPENAI_MODEL))
    if not calls:
        return None

    executor = ThreadPoolExecutor(max_workers=len(calls))
    futures = {
        executor.submit(call, api_key, model, system_prompt, user_prompt, temperature): provider
        for provider, call, api_key, model in calls
    }
    pending = set(futures)
    deadline = time.monotonic() + 4.5
    try:
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            completed, pending = wait(pending, timeout=remaining, return_when=FIRST_COMPLETED)
            if not completed:
                break
            for future in completed:
                try:
                    answer = future.result()
                    if answer:
                        return answer
                except Exception:
                    continue
        return None
    finally:
        for future in pending:
            future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)


class AdaptiveStrategySelector:
    """Selects retrieval strategy based on query characteristics and metadata filters."""

    def select(self, query: str, filters: Optional[Dict] = None) -> str:
        q = query.strip().lower()
        words = q.split()
        if filters and any(filters.values()):
            if len(words) > 12 or "compare" in q or "difference" in q:
                return "multi_query"
            return "metadata_filtered"
        if any(kw in q for kw in ("compare", "contrast", "difference", "versus", "vs", "both", "all")):
            return "multi_query"
        if len(words) <= 5 or any(kw in q for kw in ("what is", "explain", "how does", "why")):
            return "hyde"
        return "standard_hybrid"


class MultiQueryGenerator:
    """Generates alternative search queries for broader recall."""

    def generate(self, query: str, n: int = 3) -> List[str]:
        raw = _chat_completion(
            "Generate concise alternative search queries for document retrieval. Return a JSON array of strings only.",
            f"Original query: {query}\nGenerate {n} diverse search queries.",
            temperature=0.3,
        )
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    queries = [str(q).strip() for q in parsed if str(q).strip()]
                    if queries:
                        return [query] + queries[:n]
            except Exception:
                pass
        return [query]


class HyDEGenerator:
    """Generates a hypothetical document passage for dense semantic retrieval."""

    def generate(self, query: str) -> str:
        hypothetical = _chat_completion(
            "Write a concise, information-dense 3-4 sentence passage that would answer the user's question in a technical document.",
            f"Question: {query}",
            temperature=0.3,
        )
        return hypothetical or query


class ContextCompressor:
    """Deduplicates and trims retrieved chunks to stay within the LLM character budget."""

    def compress(self, chunks: List[Dict], max_chars: int = 12000) -> List[Dict]:
        seen_texts = set()
        compressed: List[Dict] = []
        total_chars = 0

        for doc in chunks:
            text = doc.get("text", "").strip()
            if not text:
                continue
            sig = text[:120].lower()
            if sig in seen_texts:
                continue
            seen_texts.add(sig)

            if total_chars + len(text) > max_chars:
                remaining = max_chars - total_chars
                if remaining > 200:
                    trimmed = dict(doc)
                    trimmed["text"] = text[:remaining] + "..."
                    compressed.append(trimmed)
                break

            compressed.append(doc)
            total_chars += len(text)

        return compressed
