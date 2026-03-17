import os
from config import CODE_ROOT, DOCS_ROOT

def read_files(base, allowed_ext):
    files = []
    if not os.path.exists(base):
        return files
    for root, _, filenames in os.walk(base):
        for f in filenames:
            if os.path.splitext(f)[1].lower() in allowed_ext:
                files.append(os.path.join(root, f))
    return sorted(files)

def is_test_file(file_path):
    normalized = file_path.replace("\\", "/").lower()
    return (
        "/src/test/" in normalized
        or normalized.endswith("test.java")
        or normalized.endswith("tests.java")
        or "/test/" in normalized
        or "/tests/" in normalized
        or normalized.endswith(".spec.ts")
    )

def collect_code_files():
    files = read_files(CODE_ROOT, {".java", ".js", ".ts", ".yml"})
    files = sorted(set(files))
    return [f for f in files if not is_test_file(f)]

def collect_doc_files():
    repo_md = read_files(CODE_ROOT, {".md"})
    docs_files = read_files(DOCS_ROOT, {".md", ".html"})
    return sorted(set(repo_md + docs_files))
