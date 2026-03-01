# RAG MVP 知识库（LLM 驱动）

一个最小可用的 RAG 知识库：
上传 txt/md 文档，使用 TF-IDF 检索相关段落，并调用本地 Ollama（qwen2.5:0.5b）生成回答，返回答案与引用段落。本机无法安装 Docker，故仅提供本地运行方式”

## 核心功能（≥3）
1. **上传资料**：POST /upload（上传 txt/md，返回 doc_id）
2. **基于资料问答（RAG）**：POST /ask（返回 answer + citations）
3. **历史记录**：GET /history（查看问答历史）

## 技术栈
- 后端：FastAPI + Uvicorn
- 检索：TF-IDF（scikit-learn）
- 本地 LLM：Ollama + qwen2.5:0.5b
- 演示：Swagger UI（/docs）

## 项目结构
- app/main.py：API 路由（upload/ask/history）与 LLM 调用
- app/rag.py：文本切分与检索（TF-IDF）
- app/store.py：历史记录（MVP 版内存存储）
- storage/：上传文件存放目录
- docs/images/ ：演示截图

## 本地运行（Windows）
```bash
pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000