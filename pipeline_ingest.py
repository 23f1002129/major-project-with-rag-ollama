import os
import re
import json
import uuid
import logging
from pathlib import Path

# --- Core Processing Libraries ---
import fitz  # PyMuPDF
import numpy as np
from tqdm import tqdm
import faiss
from sentence_transformers import SentenceTransformer

# --- CONFIGURATION ---
# All settings are here for easy modification.
CONFIG = {
    "raw_dir": Path("corpus_raw"),
    "build_dir": Path("corpus_build"),
    "embed_model_hf": "all-MiniLM-L6-v2",  # Hugging Face model for embeddings
}

# --- SETUP LOGGING ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- DERIVED PATHS ---
TEXT_DIR = CONFIG["build_dir"] / "text"
CHUNK_DIR = CONFIG["build_dir"] / "chunks"
INDEX_DIR = CONFIG["build_dir"] / "index"

def ensure_dirs():
    """Creates the necessary output directories if they don't exist."""
    for d in [CONFIG["build_dir"], TEXT_DIR, CHUNK_DIR, INDEX_DIR]:
        d.mkdir(parents=True, exist_ok=True)

def read_pdf_to_text(path: Path) -> str:
    """Extracts all text from a PDF file using PyMuPDF."""
    doc = fitz.open(path)
    text = ""
    for page in doc:
        text += page.get_text() + "\n"
    return text

def clean_text(s: str) -> str:
    """Cleans text by removing citations, extra whitespace, and page numbers."""
    s = re.sub(r'\[\d+(, ?\d+)*(-\d+)?\]', '', s)  # Removes [1], [2, 3], [4-7]
    s = re.sub(r'\s+', ' ', s)  # Replaces multiple spaces/newlines with a single space
    s = re.sub(r"Page\s+\d+\s+of\s+\d+", "", s, flags=re.I)
    return s.strip()

def chunk_text(text: str):
    """Splits clean text into meaningful chunks (paragraphs)."""
    paras = [p.strip() for p in text.split("  ") if p.strip()]
    return [p for p in paras if len(p) > 100]  # Only keep chunks with significant content

def build_plain_text():
    """Converts all PDFs in raw_dir to clean text files in build_dir."""
    logging.info("== Step 1: Converting sources to plain text ==")
    files = list(CONFIG["raw_dir"].rglob("*.pdf"))
    for f in tqdm(files, desc="Converting files"):
        try:
            txt = read_pdf_to_text(f)
            cleaned_txt = clean_text(txt)
            safe_name = re.sub(r"[^a-zA-Z0-9_\-]+", "_", f.stem)
            out_path = TEXT_DIR / f"{safe_name}.txt"
            out_path.write_text(cleaned_txt, encoding="utf-8")
        except Exception as e:
            logging.warning(f"Failed to convert {f}: {e}")

def build_chunks():
    """Chunks the clean text files and saves them to a single JSONL file."""
    logging.info("== Step 2: Chunking text files & writing JSONL ==")
    text_files = list(TEXT_DIR.rglob("*.txt"))
    out_path = CHUNK_DIR / "chunks.jsonl"
    with out_path.open("w", encoding="utf-8") as w:
        for tf in tqdm(text_files, desc="Chunking files"):
            raw = tf.read_text(encoding="utf-8")
            chunks = chunk_text(raw)
            source = tf.name
            for c in chunks:
                rec = {"id": str(uuid.uuid4()), "source": source, "content": c}
                w.write(json.dumps(rec) + "\n")
    logging.info(f"Chunks written -> {out_path}")

def huggingface_embed(texts, model_name):
    """Generates embeddings using a Hugging Face SentenceTransformer model."""
    logging.info(f"Loading SentenceTransformer model: {model_name}")

    import os
    # Prefer the new env var name; fall back to old common names
    hf_token = (
        os.getenv("HUGGINGFACE_HUB_TOKEN")
        or os.getenv("HUGGING_FACE_HUB_TOKEN")
        or os.getenv("HF_TOKEN")
    )

    if hf_token:
        try:
            model = SentenceTransformer(model_name, device="cpu", token=hf_token)  # new param
        except TypeError:
            # Older sentence-transformers versions use use_auth_token=
            model = SentenceTransformer(model_name, device="cpu", use_auth_token=hf_token)
    else:
        logging.warning("No HF token set in environment; downloads may fail on restricted networks.")
        model = SentenceTransformer(model_name, device="cpu")

    logging.info("Model loaded. Generating embeddings...")
    embeddings = model.encode(texts, show_progress_bar=True)
    return np.array(embeddings, dtype="float32")


def build_index_faiss():
    """Reads chunks, embeds them, and builds/saves the FAISS index."""
    logging.info("== Step 3: Embedding chunks and building FAISS index ==")
    chunks_path = CHUNK_DIR / "chunks.jsonl"
    lines = [json.loads(l) for l in chunks_path.open("r", encoding="utf-8")]
    texts = [r["content"] for r in lines]
    if not texts:
        logging.warning("No chunks found to index.")
        return

    embeddings = huggingface_embed(texts, CONFIG["embed_model_hf"])
    
    faiss.normalize_L2(embeddings)
    
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    
    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    with open(INDEX_DIR / "meta.jsonl", "w", encoding="utf-8") as w:
        for r in lines:
            w.write(json.dumps(r) + "\n")
    logging.info(f"FAISS index and metadata saved to {INDEX_DIR}")

def main():
    """Runs the complete ingestion pipeline."""
    ensure_dirs()
    build_plain_text()
    build_chunks()
    build_index_faiss()
    logging.info("Ingestion pipeline complete. Your knowledge base is ready!")

if __name__ == "__main__":
    main()