# Recommendations CLI demo (Cloud-ready)
import json
from dotenv import load_dotenv; load_dotenv(override=False)
from modules.embedding import embed_texts, text_embedding_dim
from modules.qdrant_helper import get_client, ensure_collection, upsert_points, recommend

BOOKS_COLLECTION = "books_rec_cli"

def main():
    books = json.load(open("data/books.json", "r", encoding="utf-8"))
    texts = [f"{b['title']} — {b['description']}" for b in books]
    payloads = [{"id": i, "title": b["title"], "author": b["author"], "year": b["year"], "description": b["description"]} for i,b in enumerate(books)]

    client = get_client(in_memory=True)
    ensure_collection(client, BOOKS_COLLECTION, size=text_embedding_dim(), distance="COSINE")
    vecs = embed_texts(texts)
    upsert_points(client, BOOKS_COLLECTION, vecs, payloads, ids=[p["id"] for p in payloads])

    seed_title = "Dune"
    seed_id = next(p["id"] for p in payloads if p["title"] == seed_title)
    print(f"Recommendations similar to: {seed_title}\n")
    res = recommend(client, BOOKS_COLLECTION, positive_ids=[seed_id], limit=5)
    for r in res:
        if r.payload["title"] == seed_title:
            continue
        print(f"- {r.payload['title']} ({r.payload['year']})  score={r.score:.3f}")

if __name__ == "__main__":
    main()
