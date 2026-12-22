import os
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
# small helper so every part uses same embedding model
_model = None
def embed(texts):
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    vecs = _model.encode(list(texts), show_progress_bar=False)
    assert vecs.shape[1] == 384, vecs.shape
    return vecs
