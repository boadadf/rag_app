import os

DATA_PATH = "/opt/sng_ai_project_assistant/data"
INDEX_PATH = "/opt/sng_ai_project_assistant/dataset"

CODE_ROOT = os.path.join(DATA_PATH, "code")
DOCS_ROOT = os.path.join(DATA_PATH, "docs")

CODE_INDEX_DIR = os.path.join(INDEX_PATH, "code")
DOCS_INDEX_DIR = os.path.join(INDEX_PATH, "docs")

CODE_EXT = {".java", ".js", ".ts", ".yml"}
DOC_EXT = {".html", ".md"}

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200