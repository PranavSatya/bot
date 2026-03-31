# GRIET QA Bot (Offline, Enterprise-Style Blueprint)

A fully offline question-answering system that uses only the GRIET website content as its knowledge base.

## Architecture

- **Data layer:** plaintext website dump (`data/griet_website.txt`) and chunked JSONL.
- **Embedding/vector layer:** local `sentence-transformers` embeddings + local FAISS index.
- **Retrieval/answer layer:** semantic retrieval followed by deterministic extractive answer ranking.
- **API layer:** FastAPI endpoints (`/ask`, `/health`) and a browser chat UI.

## Project Structure

```text
.
├─ data/
│  ├─ griet_website.txt
│  └─ chunks/
├─ embeddings/
│  └─ faiss_index/
├─ frontend/
│  ├─ index.html
│  ├─ styles.css
│  └─ app.js
├─ src/
│  ├─ preprocessing.py
│  ├─ embed_store.py
│  ├─ retriever.py
│  ├─ answer_generator.py
│  └─ api.py
├─ requirements.txt
└─ README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Build Pipeline (Offline)

1. **Prepare text chunks**

```bash
python -m src.preprocessing --input data/griet_website.txt --output data/chunks/chunks.jsonl
```

2. **Create FAISS index**

```bash
python -m src.embed_store \
  --chunks data/chunks/chunks.jsonl \
  --index embeddings/faiss_index/index.faiss \
  --metadata embeddings/faiss_index/metadata.json
```

3. **Run API + Frontend**

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

4. **Open UI**

Visit: `http://localhost:8000/`

## API Usage

### Health

```bash
curl http://localhost:8000/health
```

### Ask

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What departments are available at GRIET?","top_k":5}'
```

## Notes for Production Hardening

- Add request/response logging and tracing.
- Add periodic ingestion/index refresh job.
- Add answer confidence threshold for fallback responses.
- Add API auth, rate limits, and audit logs.
# botclg
