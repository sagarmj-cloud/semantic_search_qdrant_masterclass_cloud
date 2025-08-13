# RAG-like chatbot CLI demo (Cloud-ready)
import json
from dotenv import load_dotenv; load_dotenv(override=False)
from modules.embedding import embed_text, embed_texts, text_embedding_dim
from modules.qdrant_helper import get_client, ensure_collection, upsert_points, search

KB_COLLECTION = "knowledge_cli"

def main():
    kb = json.load(open("data/knowledge.json", "r", encoding="utf-8"))
    texts = [f"Q: {x['question']}\nA: {x['answer']}" for x in kb]
    payloads = [{"id": i, "question": x["question"], "answer": x["answer"]} for i,x in enumerate(kb)]

    client = get_client(in_memory=True)
    ensure_collection(client, KB_COLLECTION, size=text_embedding_dim(), distance="COSINE")
    vecs = embed_texts(texts)
    upsert_points(client, KB_COLLECTION, vecs, payloads, ids=[p["id"] for p in payloads])

    for q in ["What is Qdrant?", "Explain hybrid search", "How to scale Qdrant?"]:
        print(f"\nQ: {q}")
        res = search(client, KB_COLLECTION, embed_text(q), limit=3)
        for r in res:
            print(f"- {r.payload['answer']} (score={r.score:.3f})")

if __name__ == "__main__":
    main()
