import re
from typing import List, Tuple, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DOC_CACHE: Dict[str, Dict[str, Any]] = {}

def chunk_text(text: str, chunk_size: int = 450) -> List[str]:
    parts = re.split(r'[\n\r]+', text)
    parts = [p.strip() for p in parts if p.strip()]
    chunks, buf = [], ""
    for p in parts:
        if len(buf) + len(p) + 1 <= chunk_size:
            buf = (buf + " " + p).strip()
        else:
            if buf:
                chunks.append(buf)
            buf = p
    if buf:
        chunks.append(buf)
    return chunks

def build_index(doc_id: str, text: str, chunk_size: int = 450):
    chunks = chunk_text(text, chunk_size=chunk_size)
    vec = TfidfVectorizer()
    X = vec.fit_transform(chunks) if chunks else None
    DOC_CACHE[doc_id] = {"chunks": chunks, "vec": vec, "X": X}
    return len(chunks)

def retrieve_top_k(doc_id: str, query: str, k: int = 3) -> List[Tuple[int, str, float]]:
    if doc_id not in DOC_CACHE:
        return []
    chunks = DOC_CACHE[doc_id]["chunks"]
    vec = DOC_CACHE[doc_id]["vec"]
    X = DOC_CACHE[doc_id]["X"]
    if not chunks or X is None:
        return []

    q = vec.transform([query])
    sims = cosine_similarity(q, X).flatten()
    idx = sims.argsort()[::-1][:k]
    return [(int(i), chunks[int(i)], float(sims[int(i)])) for i in idx]