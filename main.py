import numpy as np
import re
from llama_cpp import Llama
from sentence_transformers import CrossEncoder

from config import CODE_INDEX_DIR, DOCS_INDEX_DIR
from models import get_embedder
from file_utils import collect_code_files, collect_doc_files
from chunkers.code_chunker import chunk_code_file
from chunkers.docs_chunker import chunk_doc_file
from index_io import save_index, load_single_index
from retrieval import retrieve_from_index_bm25, boost_exact_matches, expand_neighbors
from prompts import build_prompt


_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker


def rerank_results(question, results, top_n=6):
    if not results:
        return results

    reranker = get_reranker()
    pairs = [(question, r["text"][:3000]) for r in results]
    scores = reranker.predict(pairs)

    reranked = []
    for r, score in zip(results, scores):
        item = dict(r)
        item["rerank_score"] = float(score)
        reranked.append(item)

    reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
    return reranked[:top_n]


def build_single_index(files, kind, embedder, batch_size=16):
    texts = []
    meta = []

    for file_path in files:
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()

            chunks = chunk_code_file(file_path, content) if kind == "code" else chunk_doc_file(file_path, content)
            print(f"[{kind}] {file_path} -> {len(chunks)} chunks")

            if file_path.endswith("application.yml"):
                for c in chunks[:3]:
                    print("\n--- YAML CHUNK PREVIEW ---\n")
                    print(c[:1200])

            for i, chunk in enumerate(chunks):
                texts.append(chunk)
                meta.append({
                    "source_type": kind,
                    "file": file_path,
                    "chunk_id": i,
                    "text": chunk
                })
        except Exception as e:
            print("Skipping", file_path, e)

    if not texts:
        raise RuntimeError("No chunks generated")

    embeddings = embedder.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    ).astype(np.float32)

    return embeddings, meta


def build_indexes(batch_size=16):
    embedder = get_embedder()
    code_files = collect_code_files()
    doc_files = collect_doc_files()

    if code_files:
        emb, meta = build_single_index(code_files, "code", embedder, batch_size)
        save_index(CODE_INDEX_DIR, emb, meta)
        print("Saved code index")

    if doc_files:
        emb, meta = build_single_index(doc_files, "docs", embedder, batch_size)
        save_index(DOCS_INDEX_DIR, emb, meta)
        print("Saved docs index")


def looks_degenerate(text):
    if text is None:
        return True

    text = text.strip()
    return (
        text == ""
        or len(text) < 5
        or re.search(r'(\b\w\b)(?:\s+\1){4,}', text.lower()) is not None
        or re.search(r'(.)\1{5,}', text) is not None
    )


def ask_with_debug(llm, embedder, code_index, code_meta, code_bm25, docs_index, docs_meta, docs_bm25, question):
    code_results = retrieve_from_index_bm25(
        question, embedder, code_index, code_meta, code_bm25, 12
    )

    docs_results = retrieve_from_index_bm25(
        question, embedder, docs_index, docs_meta, docs_bm25, 16
    )

    code_results = boost_exact_matches(
        question,
        code_results,
        code_meta,
        boost_code=2.0,
        boost_yaml=2.0
    )[:12]

    docs_results = boost_exact_matches(
        question,
        docs_results,
        docs_meta,
        boost_code=0.5,
        boost_yaml=1.0
    )[:16]

    print("\n===== CODE RESULTS =====")
    for r in code_results[:5]:
        print(f"score={r['score']:.3f} file={r['file']}")

    print("\n===== DOC RESULTS =====")
    for r in docs_results[:5]:
        print(f"score={r['score']:.3f} file={r['file']}")

    code_results = expand_neighbors(code_results, code_meta)
    docs_results = expand_neighbors(docs_results, docs_meta)

    results = code_results + docs_results
    results.sort(key=lambda x: x["score"], reverse=True)

    rerank_candidates = results[:24]
    context_results = rerank_results(question, rerank_candidates, top_n=6)

    print("\n========== RERANKED CHUNKS ==========")
    for r in context_results:
        print(
            f"[{r['source_type']}] {r['file']} "
            f"chunk={r['chunk_id']} score={r['score']:.3f} "
            f"rerank={r.get('rerank_score', 0.0):.3f}"
        )

    context = "\n\n".join(
        f"[{r['source_type']} {r['file']} chunk {r['chunk_id']}]\n{r['text']}"
        for r in context_results
    )

    prompt = build_prompt(context, question)

    out = llm(
        prompt,
        max_tokens=120,
        temperature=0.1,
        top_p=0.95,
        repeat_penalty=1.05,
        stop=["<|im_end|>"]
    )

    raw_text = out["choices"][0]["text"]
    print("\n========== RAW MODEL OUTPUT ==========")
    print(repr(raw_text))

    answer = raw_text.strip()

    for marker in ["Question:", "Answer:"]:
        if marker in answer:
            answer = answer.split(marker)[0].strip()

    print("\n========== CLEANED ANSWER ==========")
    print(repr(answer))

    if looks_degenerate(answer):
        answer = "The context does not contain enough information."

    return {
        "answer": answer,
        "code_results": code_results,
        "docs_results": docs_results,
        "context_results": context_results
    }


def ask(llm, embedder, code_index, code_meta, code_bm25, docs_index, docs_meta, docs_bm25, question):
    result = ask_with_debug(
        llm, embedder,
        code_index, code_meta, code_bm25,
        docs_index, docs_meta, docs_bm25,
        question
    )
    return result["answer"]


def main():
    model_path = input("Path to GGUF model, example: /opt/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf ").strip()
    if model_path == "":
        model_path = "/opt/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf"

    llm = Llama(model_path=model_path, n_gpu_layers=20, n_ctx=4096)
    embedder = get_embedder()

    print("1 = rebuild indexes")
    print("2 = query")
    mode = input("> ").strip()

    if mode == "1":
        build_indexes(batch_size=16)
        return

    code_index, code_meta, code_bm25 = load_single_index(CODE_INDEX_DIR)
    docs_index, docs_meta, docs_bm25 = load_single_index(DOCS_INDEX_DIR)

    while True:
        q = input("\nQuestion: ")
        if q.lower() in ["exit", "quit"]:
            break

        print("\nAnswer:\n")
        print(ask(
            llm, embedder,
            code_index, code_meta, code_bm25,
            docs_index, docs_meta, docs_bm25,
            q
        ))


if __name__ == "__main__":
    main()
