import os
from typing import List
import ollama
import uuid

from dotenv import load_dotenv
load_dotenv()

import requests

# ChromaDB client
import chromadb


REPO_DIR = os.path.dirname(os.path.abspath(__file__))

API_URL = os.getenv("API_URL")
API_KEY = os.getenv("API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL")
LLM_EMBD = os.getenv("LLM_EMBD")
OLLAMA_URL = os.getenv("OLLAMA_URL")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL")
OLLAMA_EMBD = os.getenv("OLLAMA_EMBD")


def is_ollama_available() -> bool:
    """Return True if the Ollama API endpoint responds.
    Performs a simple GET to /api/ping.
    """
    if not (OLLAMA_URL and OLLAMA_MODEL):
        return False
    try:
        resp = requests.get(f"{OLLAMA_URL}", timeout=5)
        return resp.status_code == 200
    except Exception:
        return False


if not is_ollama_available():
    OLLAMA_URL = None
    print("Using cloud model")
else:
    print("Using local ollama model")


# Helper to get embeddings (same as before)
def get_embedding(text: str|list) -> list:
    if isinstance(text, str):
        text = [text]
    if OLLAMA_URL and OLLAMA_MODEL:
        return [ollama.embeddings(model=OLLAMA_EMBD, prompt=d)['embedding'] for d in text]

    elif API_URL and API_KEY:
        embds = []
        for t in text:
            resp = requests.post(f"{API_URL}/v1/embeddings", headers={"Authorization": f"Bearer {API_KEY}"},
                                 json={"model": LLM_EMBD, "input": t, "encoding_format": "float"}, timeout=30,)
            resp.raise_for_status()
            embds.append(resp.json()["data"][0]["embedding"])
        return embds

    else:
        raise RuntimeError("No embedding source configured")

class KnowledgeBase:
    def __init__(self, db_path: str = os.path.join(REPO_DIR, "chromadb")):
        self.client = chromadb.PersistentClient(path=db_path)
        # Use a single collection for all chunks
        self.col = self.client.get_or_create_collection(name="chatbot")


    def add_chunks(self, chunks: List[str]):
        embeds = get_embedding(chunks)
        ids = [str(uuid.uuid4()) for _ in range(len(chunks))]
        self.col.add(ids=ids, documents=chunks, embeddings=embeds)

    def search(self, query: str, k: int = 5) -> List[str]:
        q_emb = get_embedding(query)
        results = self.col.query(query_embeddings=q_emb, n_results=k)
        return results["documents"][0]

# Helper to generate text using the same model used for embeddings
# (OpenAI or Ollama) and returns the LLM output.

def generate_answer(prompt: str) -> str:
    if OLLAMA_URL and OLLAMA_MODEL:
        response = ollama.chat(model=OLLAMA_MODEL, messages=[{"role": "user", "content": prompt}],
                               options={'keep_alive': 30})
        return response['message']['content']

    elif API_URL and API_KEY:
        resp = requests.post(
            f"{API_URL}/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json={"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}]},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    else:
        raise RuntimeError("No LLM source configured")





