"""
Qdrant helper functions for creating collections, upserting, searching, and recommending.
Auto-detects Qdrant Cloud from environment (.env supported).
"""
import os
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient, models
from qdrant_client.http.models import Filter
from dotenv import load_dotenv

# Load .env once on import (safe no-op if missing)
load_dotenv(override=False)

def get_client(in_memory: bool = True) -> QdrantClient:
    """
    Auto-detect Qdrant Cloud via env vars; otherwise fall back to in-memory.
    Env:
      - QDRANT_URL (e.g., https://<cluster>.<region>.cloud.qdrant.io:6333)
      - QDRANT_API_KEY
      - QDRANT_PREFER_GRPC (optional: "1" to prefer gRPC)
      - QDRANT_GRPC_PORT   (optional: default "6334")
    """
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    if url and api_key:
        prefer_grpc = os.getenv("QDRANT_PREFER_GRPC", "0") == "1"
        grpc_port = int(os.getenv("QDRANT_GRPC_PORT", "6334"))
        return QdrantClient(
            url=url,
            api_key=api_key,
            prefer_grpc=prefer_grpc,
            grpc_port=grpc_port,
            timeout=60,
        )
    if in_memory:
        return QdrantClient(location=":memory:")
    return QdrantClient(url="http://localhost:6333", timeout=60)

def recreate_collection(client: QdrantClient, name: str, size: int, distance: str = "COSINE") -> None:
    dist = getattr(models.Distance, distance.upper())
    client.recreate_collection(
        collection_name=name,
        vectors_config=models.VectorParams(size=int(size), distance=dist),
    )

def ensure_collection(client: QdrantClient, name: str, size: int, distance: str = "COSINE") -> None:
    dist = getattr(models.Distance, distance.upper())
    existing = [c.name for c in client.get_collections().collections]
    if name not in existing:
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(size=int(size), distance=dist),
        )

def upsert_points(
    client: QdrantClient,
    collection: str,
    vectors: List[List[float]],
    payloads: List[Dict[str, Any]],
    ids: Optional[List[int]] = None,
) -> None:
    points = []
    if ids is None:
        ids = list(range(len(vectors)))
    for pid, vec, pay in zip(ids, vectors, payloads):
        points.append(models.PointStruct(id=pid, vector=vec, payload=pay))
    client.upsert(collection_name=collection, points=points)

def search(client: QdrantClient, collection: str, vector: List[float], limit: int = 5,
           query_filter: Optional[Filter] = None):
    return client.search(collection_name=collection, query_vector=vector,
                         limit=limit, query_filter=query_filter, with_payload=True)

def recommend(client: QdrantClient, collection: str, positive_ids: List[int], limit: int = 5,
              negative_ids: Optional[List[int]] = None):
    negative_ids = negative_ids or []
    return client.recommend(collection_name=collection, positive=positive_ids,
                            negative=negative_ids, limit=limit, with_payload=True)
