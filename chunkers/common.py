import re
from config import CHUNK_SIZE, CHUNK_OVERLAP

def normalize_text(text):
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def sliding_chunks(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks

def safe_slice_by_lines(content, start_line, end_line):
    lines = content.splitlines()
    start_idx = max(0, start_line - 1)
    end_idx = min(len(lines), end_line)
    return "\n".join(lines[start_idx:end_idx]).strip()

def split_oversize_block(block, size=CHUNK_SIZE):
    block = block.strip()
    if not block:
        return []
    if len(block) <= size:
        return [block]
    return sliding_chunks(block, size=size, overlap=CHUNK_OVERLAP)
