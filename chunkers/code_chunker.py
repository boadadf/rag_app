import os
from chunkers.common import normalize_text, sliding_chunks
from chunkers.java_chunker import extract_java_chunks
from chunkers.typescript_chunker import chunk_typescript_file
from chunkers.yaml_chunker import chunk_yaml_file

def chunk_code_file(file_path, content):
    ext = os.path.splitext(file_path)[1].lower()
    content = normalize_text(content)

    if ext == ".java":
        return extract_java_chunks(content, file_path)

    if ext == ".ts":
        return chunk_typescript_file(content)

    if ext == ".yml":
        return chunk_yaml_file(file_path, content)

    return sliding_chunks(content)
