import json
import os
import re
import numpy as np
from src.embed import embed

STORE = "data/processed/policy_store.json"
MIN_SCORE = 0.207  # chosen from Part D scores, see docs/rag_report.md

def section_chunks(path="data/raw/policies.md"):
    text = open(path, encoding="utf-8").read()
    parts = re.split(r"(?=^## P\d\d )", text, flags=re.M)
    chunks = []
    for p in parts:
        m = re.match(r"## (P\d\d) - (.+)", p.strip())
        if m:
            chunks.append({"id": m.group(1), "title": m.group(2).strip(), "text": p.strip()})
    return chunks

def fixed_chunks(path="data/raw/policies.md", size=200):
    text = open(path, encoding="utf-8").read()
    return [{"id": f"F{i+1:03d}", "text": text[i:i+size]} for i in range(0, len(text), size)]

def cosine_sim(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0

def build_store():
    chunks = section_chunks()
    vecs = embed([c["text"] for c in chunks])
    store = [{"id": c["id"], "title": c["title"], "text": c["text"],
              "vector": [float(x) for x in v]} for c, v in zip(chunks, vecs)]
    with open(STORE, "w") as f:
        json.dump(store, f)
    return store

def load_store(store=None):
    if store is not None:
        return store
    if not os.path.exists(STORE):
        return build_store()
    return json.load(open(STORE))

def retrieve(query, k=3, store=None):
    store = load_store(store)
    q = embed([query])[0]
    scored = []
    for entry in store:
        scored.append({"id": entry["id"], "text": entry["text"],
                       "score": cosine_sim(q, entry["vector"])})
    scored.sort(key=lambda x: -x["score"])
    return scored[:k]

def keyword_retrieve(query, chunks, k=3):
    from src.text import clean_text, STOP
    words = [w for w in clean_text(query).split() if w not in STOP]
    scored = []
    for c in chunks:
        text = c["text"].lower()
        score = sum(1 for w in words if w in text)
        scored.append({"id": c["id"], "text": c["text"], "score": score})
    scored.sort(key=lambda x: -x["score"])
    return scored[:k]
