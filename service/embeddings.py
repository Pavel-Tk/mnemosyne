"""Local embeddings (fastembed). Falls back to a deterministic hashed vector when
fastembed isn't installed, so the rest of the system runs in dev without the heavy
ONNX dependency. The fallback is NOT semantically meaningful — it only keeps shapes
and determinism so similarity code paths exercise. Install fastembed for real use.
"""

from __future__ import annotations

import hashlib
import math
from typing import Optional

from service.db.models import EMBED_DIM

_model = None
_fastembed_ok: Optional[bool] = None


def _try_load():
    global _model, _fastembed_ok
    if _fastembed_ok is not None:
        return
    try:
        from fastembed import TextEmbedding  # type: ignore
        from service.config import get_settings
        _model = TextEmbedding(model_name=get_settings().embed_model)
        _fastembed_ok = True
    except Exception:
        _fastembed_ok = False


def _hashed(text: str) -> list[float]:
    """Deterministic unit vector from token hashes — dev fallback only."""
    vec = [0.0] * EMBED_DIM
    for tok in text.lower().split():
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        vec[h % EMBED_DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def embed(text: str) -> list[float]:
    _try_load()
    if _fastembed_ok and _model is not None:
        return list(next(iter(_model.embed([text]))))
    return _hashed(text)


def embed_many(texts: list[str]) -> list[list[float]]:
    _try_load()
    if _fastembed_ok and _model is not None:
        return [list(v) for v in _model.embed(texts)]
    return [_hashed(t) for t in texts]


def using_real_embeddings() -> bool:
    _try_load()
    return bool(_fastembed_ok)
