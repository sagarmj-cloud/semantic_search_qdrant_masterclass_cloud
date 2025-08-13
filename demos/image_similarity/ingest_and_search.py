# Image similarity CLI demo (Cloud-ready)
from pathlib import Path
from PIL import Image
from dotenv import load_dotenv; load_dotenv(override=False)
from modules.embedding import get_image_model, image_embedding_dim
from modules.qdrant_helper import get_client, ensure_collection, upsert_points, search

IMAGES_COLLECTION = "images_cli"
DATA_DIR = Path("data/images")

def main():
    paths = [p for p in DATA_DIR.iterdir() if p.suffix.lower() in [".png", ".jpg", ".jpeg"]]
    imgs, payloads = [], []
    for i, p in enumerate(paths):
        imgs.append(Image.open(p).convert("RGB"))
        payloads.append({"id": i, "filename": p.name, "path": str(p), "label": p.stem.replace("_"," ")})

    client = get_client(in_memory=True)
    ensure_collection(client, IMAGES_COLLECTION, size=image_embedding_dim(), distance="COSINE")
    vecs = get_image_model().encode(imgs, normalize_embeddings=True).tolist()
    upsert_points(client, IMAGES_COLLECTION, vecs, payloads, ids=[p["id"] for p in payloads])

    qimg = imgs[0]
    print("Query image:", payloads[0]["filename"])
    qvec = get_image_model().encode([qimg], normalize_embeddings=True)[0].tolist()
    res = search(client, IMAGES_COLLECTION, qvec, limit=5)
    for r in res:
        print(f"- {r.payload['filename']}  score={r.score:.3f}")

if __name__ == "__main__":
    main()
