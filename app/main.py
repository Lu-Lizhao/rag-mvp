from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import os, uuid, subprocess, time

from app.rag import build_index, retrieve_top_k
from app.store import add_history, list_history

app = FastAPI(title="RAG MVP Knowledge Base")

STORAGE_DIR = "storage"
os.makedirs(STORAGE_DIR, exist_ok=True)

class AskReq(BaseModel):
    doc_id: str
    question: str

def load_doc_text(doc_id: str) -> str:
    path = os.path.join(STORAGE_DIR, f"{doc_id}.txt")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

@app.get("/ping")
def ping():
    return {"ok": True}

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not (file.filename.endswith(".txt") or file.filename.endswith(".md")):
        raise HTTPException(status_code=400, detail="Only .txt or .md supported in MVP")
    content = (await file.read()).decode("utf-8", errors="ignore")
    doc_id = uuid.uuid4().hex[:8]
    save_path = os.path.join(STORAGE_DIR, f"{doc_id}.txt")
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(content)

    # 建索引（缓存 TF-IDF），避免每次 ask 都 fit
    n_chunks = build_index(doc_id, content, chunk_size=450)

    return {"doc_id": doc_id, "filename": file.filename, "chunks": n_chunks}

@app.post("/ask")
def ask(req: AskReq):
    try:
        _ = load_doc_text(req.doc_id)  # 仅用于校验 doc_id 存在
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="doc_id not found")

    t0 = time.time()
    top = retrieve_top_k(req.doc_id, req.question, k=3)
    citations = [{"index": i, "text": t, "score": s} for (i, t, s) in top]

    prompt = (
        "你是一个严谨的知识库助手，只能依据引用资料回答，不要编造。\n"
        f"问题：{req.question}\n\n"
        "引用资料：\n" +
        "\n".join([f"[{c['index']}] {c['text']}" for c in citations]) +
        "\n\n要求：\n"
        "1) 只根据引用资料回答，资料未提及就说“资料未提及”。\n"
        "2) 句末标注引用编号，如（引用[0][2]）。\n"
        "3) 输出用中文，尽量简洁。\n"
    )

    try:
        proc = subprocess.run(
            ["ollama", "run", "qwen2.5:0.5b"],
            input=prompt.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ollama call failed: {e}")

    answer = proc.stdout.decode("utf-8", errors="ignore").strip()
    if not answer:
        err = proc.stderr.decode("utf-8", errors="ignore").strip()
        answer = f"LLM 无输出（请检查 Ollama 是否可用）。stderr: {err[:200]}"

    latency_ms = int((time.time() - t0) * 1000)

    add_history(req.doc_id, req.question, answer, citations)
    return {
        "answer": answer,
        "citations": citations,
        "model": "qwen2.5:0.5b",
        "latency_ms": latency_ms
    }

@app.get("/history")
def history():
    return {"items": list_history()}