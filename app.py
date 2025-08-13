# Cloud-ready Streamlit app with robust dim detection + .env support
import os, json
from pathlib import Path
from typing import Dict
from dotenv import load_dotenv

# Load .env (if present) and map Streamlit secrets to env
load_dotenv(override=False)
try:
    import streamlit as st
    for k in ("QDRANT_URL","QDRANT_API_KEY","QDRANT_PREFER_GRPC","QDRANT_GRPC_PORT","QDRANT_RESET"):
        if k in st.secrets:
            os.environ[k] = str(st.secrets[k])
except Exception:
    pass

import streamlit as st
from PIL import Image

from modules.embedding import (
    embed_text, embed_texts, embed_image, text_embedding_dim, image_embedding_dim,
    get_image_model
)
from modules.qdrant_helper import get_client, recreate_collection, ensure_collection, upsert_points, search, recommend

DATA_DIR = Path(__file__).parent / "data"
BOOKS_FILE = DATA_DIR / "books.json"
KNOWLEDGE_FILE = DATA_DIR / "knowledge.json"
IMAGES_DIR = DATA_DIR / "images"

BOOKS_COLLECTION = "books"
IMAGES_COLLECTION = "images"
KNOWLEDGE_COLLECTION = "knowledge"

st.set_page_config(page_title="Semantic Search + Qdrant (Cloud-Ready)", layout="wide")

@st.cache_resource(show_spinner=True)
def bootstrap() -> Dict[str, any]:
    # Initialize models and client once
    text_dim = text_embedding_dim()
    image_dim = image_embedding_dim()
    client = get_client(in_memory=True)

    # Load data
    books = json.loads(BOOKS_FILE.read_text(encoding="utf-8"))
    knowledge = json.loads(KNOWLEDGE_FILE.read_text(encoding="utf-8"))
    image_files = [p for p in IMAGES_DIR.iterdir() if p.suffix.lower() in [".png", ".jpg", ".jpeg"]]

    # Reset or ensure collections
    RESET = os.getenv("QDRANT_RESET", "0") == "1"  # default: keep in Cloud
    if RESET:
        recreate_collection(client, BOOKS_COLLECTION, size=text_dim, distance="COSINE")
        recreate_collection(client, IMAGES_COLLECTION, size=image_dim, distance="COSINE")
        recreate_collection(client, KNOWLEDGE_COLLECTION, size=text_dim, distance="COSINE")
    else:
        ensure_collection(client, BOOKS_COLLECTION, size=text_dim, distance="COSINE")
        ensure_collection(client, IMAGES_COLLECTION, size=image_dim, distance="COSINE")
        ensure_collection(client, KNOWLEDGE_COLLECTION, size=text_dim, distance="COSINE")

    # --- Books collection ---
    # We always upsert our small demo set; upserts replace existing ids
    book_payloads, book_texts = [], []
    for i, b in enumerate(books):
        book_payloads.append({"id": i, "title": b["title"], "author": b["author"], "year": b["year"], "description": b["description"]})
        book_texts.append(f"{b['title']} — {b['description']}")
    book_vectors = embed_texts(book_texts)
    upsert_points(client, BOOKS_COLLECTION, book_vectors, book_payloads, ids=list(range(len(book_payloads))))

    # --- Images collection ---
    img_payloads, img_images = [], []
    for i, p in enumerate(sorted(image_files)):
        label = p.stem.replace("_", " ")
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            continue
        img_images.append(img)
        img_payloads.append({"id": i, "filename": p.name, "path": str(p), "label": label})
    if img_images:
        img_vectors = get_image_model().encode(img_images, normalize_embeddings=True).tolist()
        upsert_points(client, IMAGES_COLLECTION, img_vectors, img_payloads, ids=list(range(len(img_payloads))))

    # --- Knowledge collection ---
    kb_payloads, kb_texts = [], []
    for i, qa in enumerate(knowledge):
        kb_payloads.append({"id": i, "question": qa["question"], "answer": qa["answer"]})
        kb_texts.append(f"Q: {qa['question']}\nA: {qa['answer']}")
    kb_vectors = embed_texts(kb_texts)
    upsert_points(client, KNOWLEDGE_COLLECTION, kb_vectors, kb_payloads, ids=list(range(len(kb_payloads))))

    return {"client": client, "books": books, "images": [str(p) for p in image_files], "knowledge": knowledge}

state = bootstrap()
client = state["client"]
books = state["books"]

st.sidebar.title("🔎 Semantic Search Masterclass")
section = st.sidebar.radio("Choose a demo:", ["Text Semantic Search", "Image Similarity", "Recommendations", "Chatbot Memory (RAG)"])

if section == "Text Semantic Search":
    st.header("Text Semantic Search (Books)")
    col1, col2 = st.columns([2, 1])
    with col1:
        query = st.text_input("Enter your search query (natural language):", placeholder="e.g., alien invasion on Earth")
        topk = st.slider("Top-K results", 1, 10, 5)
        if st.button("Search") and query.strip():
            qvec = embed_text(query)
            results = search(client, BOOKS_COLLECTION, qvec, limit=topk)
            for r in results:
                p = r.payload
                with st.expander(f"📖 {p['title']} — {p['author']} ({p['year']})  ·  Score: {r.score:.3f}", expanded=True):
                    st.write(p["description"])
    with col2:
        st.subheader("How it works")
        st.markdown("""
        1. Encode the query and book descriptions into embeddings.\n
        2. Store vectors + metadata in Qdrant (Cloud or in-memory).\n
        3. Retrieve nearest neighbors by **cosine similarity**.\n
        4. Show results with titles, authors, and scores.
        """)

elif section == "Image Similarity":
    st.header("Image Similarity Search (CLIP)")
    left, right = st.columns([1,2])
    with left:
        uploaded = st.file_uploader("Upload an image (PNG/JPG)", type=["png","jpg","jpeg"])
        topk = st.slider("Top-K similar images", 1, 10, 6)
        run = st.button("Find Similar")
    with right:
        if run and uploaded is not None:
            from modules.embedding import embed_image
            qimg = Image.open(uploaded).convert("RGB")
            st.image(qimg, caption="Query Image", width=300)
            qvec = embed_image(qimg)
            results = search(client, IMAGES_COLLECTION, qvec, limit=topk)
            cols = st.columns(3)
            for i, r in enumerate(results):
                p = r.payload
                with cols[i % 3]:
                    try:
                        st.image(p["path"], caption=f"{p['label']}  ·  {r.score:.3f}", use_column_width=True)
                    except:
                        st.write(f"{p['filename']}  — score {r.score:.3f}")
        else:
            st.info("Upload an image and click **Find Similar** to see visually similar items from the sample set.")

elif section == "Recommendations":
    st.header("Content-Based Recommendations (Books)")
    titles = [b["title"] for b in books]
    choice = st.selectbox("Pick a book to get similar recommendations:", options=titles)
    topk = st.slider("Top-K recommendations", 1, 10, 5)
    if st.button("Recommend"):
        book_id = titles.index(choice)
        results = recommend(client, BOOKS_COLLECTION, positive_ids=[book_id], limit=topk+1)
        shown = 0
        for r in results:
            p = r.payload
            if p["title"] == choice:
                continue
            st.write(f"• **{p['title']}** — {p['author']} ({p['year']})  ·  Score: {r.score:.3f}")
            shown += 1
            if shown >= topk:
                break
    st.caption("Recommendations use vector similarity to find neighbors near the selected title's embedding.")

elif section == "Chatbot Memory (RAG)":
    st.header("Chatbot with Vector-Based Context (RAG-style)")
    question = st.text_input("Ask a question:", placeholder="e.g., What is hybrid search?")
    topk = st.slider("Retrieve top-K contexts", 1, 5, 3)
    if st.button("Retrieve Answer") and question.strip():
        qvec = embed_text(question)
        results = search(client, KNOWLEDGE_COLLECTION, qvec, limit=topk)
        st.subheader("Retrieved Context")
        for r in results:
            p = r.payload
            st.markdown(f"**Q:** {p['question']}\n\n**A:** {p['answer']}\n\n_Score: {r.score:.3f}_")
        st.subheader("Simulated Response")
        if results:
            top = results[0].payload
            st.write(top["answer"])
        else:
            st.write("No relevant context found.")
    with st.expander("How this works"):
        st.markdown("""
        - We encode each FAQ/doc chunk into a vector and store it in Qdrant.\n
        - Your question is embedded and used to query the vector index.\n
        - The top contexts are displayed and used to **simulate** an answer.\n
        - In production, you would pass these contexts to an LLM for grounded generation.
        """)
