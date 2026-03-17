import re
import faiss
import numpy as np
from models import code_tokenize

def extract_exact_literals(question):
    literals = []

    dotted = re.findall(r'\b[a-zA-Z0-9_-]+(?:\.[a-zA-Z0-9_-]+)+\b', question)
    literals.extend(dotted)

    quoted = re.findall(r'"([^"]+)"|\'([^\']+)\'', question)
    for q1, q2 in quoted:
        lit = q1 or q2
        if lit:
            literals.append(lit)

    return list(dict.fromkeys(literals))

def extract_query_identifiers(question):
    return list(dict.fromkeys(re.findall(r'\b[A-Za-z]+(?:[A-Z][A-Za-z0-9]+)+\b', question)))

def extract_query_config_keys(question):
    keys = re.findall(r'\b[a-zA-Z0-9_-]+(?:\.[a-zA-Z0-9_-]+)+\b', question)
    return list(dict.fromkeys(keys))

def looks_like_yaml_chunk(text, file_path):
    fp = file_path.lower()
    if fp.endswith(".yml") or fp.endswith(".yaml"):
        return True
    return "SECTION:" in text and "FILE:" in text and "FLATTENED_KEYS:" in text

def boost_exact_matches(question, results, meta, boost_code=2.0, boost_yaml=2.0, boost_literal=4.0):
    identifiers = extract_query_identifiers(question)
    config_keys = extract_query_config_keys(question)
    literals = extract_exact_literals(question)

    boosted = {(r["file"], r["chunk_id"], r["source_type"]): dict(r) for r in results}

    for r in results:
        text = r["text"]
        text_lower = text.lower()
        file_path = r["file"]
        key = (r["file"], r["chunk_id"], r["source_type"])

        extra = 0.0

        for lit in literals:
            if lit.lower() in text_lower:
                extra += boost_literal

        for ident in identifiers:
            if ident in text or ident.lower() in file_path.lower():
                extra += boost_code

        if looks_like_yaml_chunk(text, file_path):
            for cfg in config_keys:
                if cfg.lower() in text_lower or cfg.lower() in file_path.lower():
                    extra += boost_yaml

        r["score"] += extra

    return sorted(results, key=lambda x: x["score"], reverse=True)

def retrieve_from_index_bm25(question, embedder, index, meta, bm25, k):
    q = embedder.encode([question], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    faiss.normalize_L2(q)
    dense_scores, dense_ids = index.search(q, max(k, 20))

    bm25_scores = bm25.get_scores(code_tokenize(question))
    bm25_ranked = np.argsort(bm25_scores)[::-1][:max(k, 20)]

    rrf_scores = {}
    rrf_k = 60

    for rank, idx in enumerate(dense_ids[0]):
        if idx < 0:
            continue
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)

    for rank, idx in enumerate(bm25_ranked):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)

    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    results = []
    for idx, score in ranked[:k]:
        results.append({
            "score": float(score),
            "file": meta[idx]["file"],
            "chunk_id": meta[idx]["chunk_id"],
            "source_type": meta[idx]["source_type"],
            "text": meta[idx]["text"]
        })
    return results

def retrieve_from_index(question, embedder, index, meta, bm25, k):
    q = embedder.encode([question], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    faiss.normalize_L2(q)
    scores, ids = index.search(q, k)

    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0:
            continue
        results.append({
            "score": float(score),
            "file": meta[idx]["file"],
            "chunk_id": meta[idx]["chunk_id"],
            "source_type": meta[idx]["source_type"],
            "text": meta[idx]["text"]
        })
    return results

def expand_neighbors(results, meta):
    expanded = list(results)
    seen = {(r["file"], r["chunk_id"]) for r in expanded}

    for r in results:
        cid = r["chunk_id"]
        file = r["file"]

        for m in meta:
            if m["file"] != file:
                continue

            if m["chunk_id"] in (cid - 1, cid + 1):
                key = (m["file"], m["chunk_id"])

                if key not in seen:
                    expanded.append({
                        "score": r["score"] * 0.9,
                        "file": m["file"],
                        "chunk_id": m["chunk_id"],
                        "source_type": m["source_type"],
                        "text": m["text"]
                    })
                    seen.add(key)

    return expanded
