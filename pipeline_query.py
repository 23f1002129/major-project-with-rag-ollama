import os
import json
from pathlib import Path
import numpy as np
import requests
import faiss
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
load_dotenv()

# --- CONFIGURATION ---
INDEX_DIR = Path("corpus_build/index")
EMBED_MODEL_HF = "all-MiniLM-L6-v2"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "phi3:mini")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
TOP_K = int(os.getenv("TOP_K", "3"))

print("Loading FAISS index...")
index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
print("Loading metadata...")
meta = [json.loads(l) for l in open(INDEX_DIR / "meta.jsonl", "r", encoding="utf-8")]
print("Loading embedding model...")
embed_model = SentenceTransformer(EMBED_MODEL_HF, device='cpu')
print("Models and data loaded.")

def huggingface_embed(text):
    return embed_model.encode([text], show_progress_bar=False, normalize_embeddings=True)

def search(query: str, top_k=TOP_K):
    query_embedding = huggingface_embed(query)
    scores, ids = index.search(query_embedding, top_k)
    hits = []
    for i, idx in enumerate(ids[0]):
        if idx == -1: continue
        hits.append({
            "score": float(scores[0][i]),
            "source": meta[idx]["source"],
            "content": meta[idx]["content"]
        })
    return hits

def call_ollama(prompt: str) -> str:
    url = f"{OLLAMA_HOST}/api/generate"
    payload = {"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}
    try:
        # --- THIS IS THE FIX ---
        # Increased timeout from 180 (3 mins) to 600 (10 mins)
        r = requests.post(url, json=payload, timeout=600)
        r.raise_for_status()
        return r.json().get("response", "").strip()
    except requests.RequestException as e:
        print(f"Error calling Ollama: {e}")
        return "Error: Could not get a response from Ollama."