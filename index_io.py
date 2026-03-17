import os
import json
import pickle
import faiss
from rank_bm25 import BM25Okapi
from models import code_tokenize

def save_index(index_dir, embeddings, meta):
    os.makedirs(index_dir, exist_ok=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, os.path.join(index_dir, "index.faiss"))

    with open(os.path.join(index_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)

    texts = [m["text"] for m in meta]
    tokenized = [code_tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized)

    with open(os.path.join(index_dir, "bm25.pkl"), "wb") as f:
        pickle.dump(bm25, f)

def load_single_index(index_dir):
    index = faiss.read_index(os.path.join(index_dir, "index.faiss"))
    with open(os.path.join(index_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(index_dir, "bm25.pkl"), "rb") as f:
        bm25 = pickle.load(f)
    return index, meta, bm25
