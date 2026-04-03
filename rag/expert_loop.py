"""
Task 4: Offline diagnostic — retrieve from ChromaDB, then Ollama LLM with cite-the-context prompt.
"""
from __future__ import annotations

import json
import textwrap
from typing import Any

import chromadb
import requests
from chromadb.utils import embedding_functions

from config.settings import Settings
from orchestration.danger_zone import AlertPayload


def run_diagnostic_report(alert: AlertPayload, settings: Settings | None = None) -> str:
    settings = settings or Settings()
    query = textwrap.dedent(
        f"""
        Turbofan unit {alert.unit_id} predicted RUL {alert.rul:.1f} cycles.
        Reason: {alert.reason}. Snapshot s11={alert.sensor_snapshot.get('s11', 0):.4f} s14={alert.sensor_snapshot.get('s14', 0):.4f}.
        Signature details: {json.dumps(alert.details, default=str)}.
        """
    ).strip()

    context_blocks: list[str] = []
    try:
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.nomic_model,
            trust_remote_code=True,
        )
        client = chromadb.PersistentClient(path=str(settings.chroma_path))
        collection = client.get_collection(name=settings.rag_collection, embedding_function=ef)
        res = collection.query(query_texts=[query], n_results=settings.rag_top_k)
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        for i, doc in enumerate(docs):
            meta = metas[i] if i < len(metas) else {}
            src = (meta or {}).get("source", "unknown")
            context_blocks.append(f"[Source {i+1}: {src}]\n{doc}")
    except Exception as e:
        context_blocks.append(f"(Retrieval unavailable: {e})")

    context = "\n\n---\n\n".join(context_blocks) if context_blocks else "(No manual chunks indexed.)"

    prompt = textwrap.dedent(
        f"""
        You are an industrial maintenance expert. Answer using ONLY the Context below.
        If the Context does not contain enough information, say what is missing and give safe generic checks only.
        Structure your answer with sections: Technical context, Actionable repair steps, Parts / part numbers (from Context only).

        Context:
        {context}

        Question: What maintenance actions apply for this degrading unit, and which parts are referenced?
        """
    ).strip()

    url = f"{settings.ollama_host.rstrip('/')}/api/generate"
    payload: dict[str, Any] = {
        "model": settings.ollama_model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1},
    }
    try:
        r = requests.post(url, json=payload, timeout=300)
        r.raise_for_status()
        data = r.json()
        return str(data.get("response", "")).strip() or "(Empty LLM response)"
    except Exception as e:
        return f"Ollama request failed ({e}). Ensure Ollama is running and model `{settings.ollama_model}` is pulled."
