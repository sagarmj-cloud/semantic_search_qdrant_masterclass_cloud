# Semantic Search & Vector Database Masterclass (Qdrant Cloud-Ready)

Interactive demos for a hands-on session covering:
- **Text Semantic Search** (books)
- **Image Similarity** (CLIP)
- **Content-Based Recommendations**
- **Chatbot with Vector-Based Context (RAG-style)**

Runs against **Qdrant Cloud** via `.env` or falls back to **in-memory** if creds are missing.

## Quick Start

```bash
cp .env.example .env
# edit .env and set QDRANT_URL and QDRANT_API_KEY

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m streamlit run app.py
```

> First run downloads embedding models; give it a minute.

## Env variables (in .env)

- `QDRANT_URL` – e.g., `https://<cluster>.<region>.cloud.qdrant.io:6333`
- `QDRANT_API_KEY` – from Qdrant Cloud
- `QDRANT_PREFER_GRPC=1` (optional, use gRPC on port 6334)
- `QDRANT_GRPC_PORT=6334` (optional)
- `QDRANT_RESET=0` (default keep collections; set `1` to drop & recreate on startup)

## Notes
- Robust dimension detection avoids issues where CLIP dims could be `None`.
- Demos are small and re-upsert points on startup (idempotent). For larger data, batch uploads.
