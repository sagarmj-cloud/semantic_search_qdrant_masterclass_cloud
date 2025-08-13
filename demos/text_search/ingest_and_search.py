# Semantic text search CLI demo (Cloud-ready)
import json
from dotenv import load_dotenv; load_dotenv(override=False)
from modules.embedding import embed_texts, text_embedding_dim
from modules.qdrant_helper import get_client, recreate_collection, ensure_collection, upsert_points, search

BOOKS_COLLECTION = "books_cli"

def main():
    books = json.load(open("data/books.json", "r", encoding="utf-8"))
    texts = [f"{b['title']} — {b['description']}" for b in books]
    payloads = [{"id": i, "title": b["title"], "author": b["author"], "year": b["year"], "description": b["description"]} for i,b in enumerate(books)]

    client = get_client(in_memory=True)
    ensure_collection(client, BOOKS_COLLECTION, size=text_embedding_dim(), distance="COSINE")
    vecs = embed_texts(texts)
    upsert_points(client, BOOKS_COLLECTION, vecs, payloads, ids=[p["id"] for p in payloads])

    for q in ["alien invasion", "dystopian society", "survival on Mars"]:
        print(f"\nQuery: {q}")
        res = search(client, BOOKS_COLLECTION, embed_texts([q])[0], limit=3)
        for r in res:
            p = r.payload
            print(f"- {p['title']} ({p['year']})  score={r.score:.3f}")

if __name__ == "__main__":
    main()
