# build_index.py
import os
import glob
import re
import json
import requests
from tqdm import tqdm
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb

# ====== OPTIONAL: DOCX support (skips .docx if python-docx not installed) ======
try:
    from docx import Document  # python-docx
    HAS_PYDOCX = True
except Exception:
    HAS_PYDOCX = False
# ==============================================================================

# ====== CONFIG ======
DOCS_DIR = "./corpus_raw"
DB_DIR   = "./chroma_db"
COLLECTION_NAME = "rag_docs"

EMBED_MODEL = "nomic-embed-text"                    # already pulled
EMBED_URL   = "http://localhost:11434/api/embeddings"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
BATCH = 32  # how many chunks we send to Ollama in one loop (still 1 req/chunk, but we commit to DB in batches)
# ====================

def clean_text(t: str) -> str:
    if not t:
        return ""
    t = t.replace("\x00", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()

def chunker(text: str):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


def read_pdf_pages(path):
    """Return list of (page_no, text) tuples, 1-indexed pages."""
    pages = []
    reader = PdfReader(path)
    for i, page in enumerate(reader.pages):
        txt = page.extract_text() or ""
        pages.append((i + 1, txt))
    return pages

def read_docx(path):
    if not HAS_PYDOCX:
        return ""
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs)

def read_txt(path):
    return open(path, "r", encoding="utf-8", errors="ignore").read()

def read_html(path):
    raw = open(path, "r", encoding="utf-8", errors="ignore").read()
    try:
        import html2text
        return html2text.HTML2Text().handle(raw)
    except Exception:
        return re.sub(r"<[^>]+>", " ", raw)

# ---------- Embeddings (per-chunk via 'prompt') ----------
def _is_valid_vec(v):
    return isinstance(v, (list, tuple)) and len(v) > 0 and all(isinstance(x, (int, float)) for x in v)

def embed_one_ollama(text: str):
    """
    Call Ollama /api/embeddings with a single prompt.
    Supports response shapes:
      - {"embedding": [..]}
      - {"embeddings": [[..]]}
    Raises with helpful message on error.
    """
    try:
        r = requests.post(
            EMBED_URL,
            json={"model": EMBED_MODEL, "prompt": text},
            timeout=300,
        )
        r.raise_for_status()
        data = r.json()
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"HTTP error talking to Ollama: {e}")
    except ValueError as e:
        raise RuntimeError(f"Bad JSON from Ollama: {e}")

    if "error" in data:
        raise RuntimeError(f"Ollama embeddings error: {data['error']}")

    if "embedding" in data:
        vec = data["embedding"]
        return vec if _is_valid_vec(vec) else None

    if "embeddings" in data:
        vecs = data["embeddings"]
        if isinstance(vecs, list) and len(vecs) > 0 and _is_valid_vec(vecs[0]):
            return vecs[0]
        return None

    # Unexpected payload
    print(f"[warn] Unexpected embeddings response: {json.dumps(data)[:300]}")
    return None

def embed_many_ollama(texts, label=""):
    """
    Embed a list of texts by calling embed_one_ollama per item.
    Returns list[Optional[vector]], same length as texts.
    """
    out = []
    for i, t in enumerate(texts):
        try:
            vec = embed_one_ollama(t)
            if vec is None:
                preview = (t[:120] + "...") if isinstance(t, str) and len(t) > 120 else t
                print(f"[error] Invalid embedding (empty) for item {i} in {label}. Skipping.\n>> {preview}")
            out.append(vec)
        except Exception as e:
            preview = (t[:120] + "...") if isinstance(t, str) and len(t) > 120 else t
            print(f"[error] Failed embedding item {i} in {label}: {e}\n>> {preview}")
            out.append(None)
    return out
# ---------------------------------------------------------

def add_to_collection(coll, ids, docs, metas, embs):
    kept = [(i, d, m, e) for i, d, m, e in zip(ids, docs, metas, embs) if _is_valid_vec(e)]
    if not kept:
        return 0
    f_ids  = [k[0] for k in kept]
    f_docs = [k[1] for k in kept]
    f_mets = [k[2] for k in kept]
    f_embs = [k[3] for k in kept]
    coll.add(ids=f_ids, documents=f_docs, metadatas=f_mets, embeddings=f_embs)
    return len(kept)

if __name__ == "__main__":
    os.makedirs(DB_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=DB_DIR)
    coll = client.get_or_create_collection(name=COLLECTION_NAME)

    # Collect files
    patterns = ["*.pdf", "*.txt", "*.md", "*.html", "*.htm"]
    if HAS_PYDOCX:
        patterns.append("*.docx")

    files = []
    for ext in patterns:
        files += glob.glob(os.path.join(DOCS_DIR, "**", ext), recursive=True)

    print(f"Found {len(files)} files in {DOCS_DIR}")
    total_added = 0

    for path in tqdm(files):
        base = os.path.basename(path)
        ext = os.path.splitext(path)[1].lower()

        # ----- PDF: page-aware ingestion -----
        if ext == ".pdf":
            try:
                page_texts = read_pdf_pages(path)
            except Exception as e:
                print(f"[warn] Skipping PDF (read error): {path} ({e})")
                continue

            for page_no, page_text in page_texts:
                page_text = clean_text(page_text)
                if not page_text:
                    continue
                chunks = chunker(page_text)
                if not chunks:
                    continue

                for bi in range(0, len(chunks), BATCH):
                    batch = chunks[bi:bi+BATCH]
                    embs  = embed_many_ollama(batch, label=f"{base}:p{page_no}#{bi//BATCH}")
                    ids   = [f"{base}::p{page_no}::c{bi+j}" for j in range(len(batch))]
                    metas = [{"source": path, "page": page_no} for _ in batch]
                    added = add_to_collection(coll, ids, batch, metas, embs)
                    total_added += added

        # ----- DOCX -----
        elif ext == ".docx" and HAS_PYDOCX:
            try:
                text = clean_text(read_docx(path))
            except Exception as e:
                print(f"[warn] Skipping DOCX (read error): {path} ({e})")
                continue
            if not text:
                continue
            chunks = chunker(text)
            for bi in range(0, len(chunks), BATCH):
                batch = chunks[bi:bi+BATCH]
                embs  = embed_many_ollama(batch, label=f"{base}#{bi//BATCH}")
                ids   = [f"{base}::c{bi+j}" for j in range(len(batch))]
                metas = [{"source": path} for _ in batch]
                added = add_to_collection(coll, ids, batch, metas, embs)
                total_added += added

        # ----- TXT / MD -----
        elif ext in [".txt", ".md"]:
            try:
                text = clean_text(read_txt(path))
            except Exception as e:
                print(f"[warn] Skipping text (read error): {path} ({e})")
                continue
            if not text:
                continue
            chunks = chunker(text)
            for bi in range(0, len(chunks), BATCH):
                batch = chunks[bi:bi+BATCH]
                embs  = embed_many_ollama(batch, label=f"{base}#{bi//BATCH}")
                ids   = [f"{base}::c{bi+j}" for j in range(len(batch))]
                metas = [{"source": path} for _ in batch]
                added = add_to_collection(coll, ids, batch, metas, embs)
                total_added += added

        # ----- HTML / HTM -----
        elif ext in [".html", ".htm"]:
            try:
                text = clean_text(read_html(path))
            except Exception as e:
                print(f"[warn] Skipping HTML (read error): {path} ({e})")
                continue
            if not text:
                continue
            chunks = chunker(text)
            for bi in range(0, len(chunks), BATCH):
                batch = chunks[bi:bi+BATCH]
                embs  = embed_many_ollama(batch, label=f"{base}#{bi//BATCH}")
                ids   = [f"{base}::c{bi+j}" for j in range(len(batch))]
                metas = [{"source": path} for _ in batch]
                added = add_to_collection(coll, ids, batch, metas, embs)
                total_added += added

        else:
            print(f"[info] Skipping unsupported file: {path}")

    print(f"✅ Index build complete (ChromaDB at {DB_DIR}) — added {total_added} chunks")
