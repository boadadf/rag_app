import re
from sentence_transformers import SentenceTransformer

def get_embedder(batch_size=16, use_cuda=True):
    device = "cuda" if use_cuda else "cpu"
    try:
        embedder = SentenceTransformer("BAAI/bge-base-en-v1.5", device=device)
        print(f"Embedding model running on {device}")
        return embedder
    except Exception as e:
        print(f"CUDA unavailable, falling back to CPU: {e}")
        return SentenceTransformer("BAAI/bge-base-en-v1.5", device="cpu")

def code_tokenize(text):
    raw_tokens = re.findall(r"[A-Za-z0-9_./\\-]+", text)
    out = []

    for tok in raw_tokens:
        tok = tok.strip()
        if not tok:
            continue

        lowered = tok.lower()
        out.append(lowered)

        split = re.sub(r'([a-z0-9])([A-Z])', r'\1 \2', tok)
        split = split.replace("_", " ")
        split = split.replace("-", " ")
        split = split.replace(".", " ")
        split = split.replace("/", " ")
        split = split.replace("\\", " ")
        out.extend(re.findall(r"[a-z0-9]+", split.lower()))

    return out
