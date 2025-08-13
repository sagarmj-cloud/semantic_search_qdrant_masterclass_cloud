"""
Embedding utilities for text and images using Sentence-Transformers.
Robustly determines embedding dimensions even if get_sentence_embedding_dimension returns None.
"""
from functools import lru_cache
from typing import Iterable, List
from PIL import Image
from sentence_transformers import SentenceTransformer
import numpy as np

TEXT_MODEL_NAME = "all-MiniLM-L6-v2"
IMAGE_MODEL_NAME = "clip-ViT-B-32"

@lru_cache(maxsize=1)
def get_text_model() -> SentenceTransformer:
    return SentenceTransformer(TEXT_MODEL_NAME)

@lru_cache(maxsize=1)
def get_image_model() -> SentenceTransformer:
    return SentenceTransformer(IMAGE_MODEL_NAME)

def embed_texts(texts: Iterable[str], normalize: bool = True) -> List[List[float]]:
    model = get_text_model()
    vectors = model.encode(list(texts), normalize_embeddings=normalize)
    if hasattr(vectors, "tolist"):
        return vectors.tolist()
    return [list(v) for v in vectors]

def embed_text(text: str, normalize: bool = True) -> List[float]:
    return embed_texts([text], normalize=normalize)[0]

def _dummy_image(size=(224,224), color=(0,0,0)) -> Image.Image:
    arr = np.zeros((size[0], size[1], 3), dtype=np.uint8)
    return Image.fromarray(arr)

def embed_images(images: Iterable[Image.Image], normalize: bool = True) -> List[List[float]]:
    model = get_image_model()
    vectors = model.encode(list(images), normalize_embeddings=normalize)
    if hasattr(vectors, "tolist"):
        return vectors.tolist()
    return [list(v) for v in vectors]

def embed_image(image: Image.Image, normalize: bool = True) -> List[float]:
    return embed_images([image], normalize=normalize)[0]

def text_embedding_dim() -> int:
    model = get_text_model()
    try:
        dim = model.get_sentence_embedding_dimension()
        if isinstance(dim, int) and dim > 0:
            return int(dim)
    except Exception:
        pass
    # Fallback: compute a sample embedding
    vec = model.encode(["dimension probe"], normalize_embeddings=True)[0]
    return int(len(vec))

def image_embedding_dim() -> int:
    model = get_image_model()
    try:
        dim = model.get_sentence_embedding_dimension()
        if isinstance(dim, int) and dim > 0:
            return int(dim)
    except Exception:
        pass
    # Fallback: run a dummy image through the encoder
    vec = model.encode([_dummy_image()], normalize_embeddings=True)[0]
    return int(len(vec))
