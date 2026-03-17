import os
from chunkers.common import normalize_text
from config import CHUNK_SIZE

def infer_service_name(file_path):
    parts = file_path.replace("\\", "/").split("/")
    if "code" in parts:
        idx = parts.index("code")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    return "unknown"

def chunk_yaml_file(file_path, content):
    content = normalize_text(content)
    lines = content.split("\n")

    flat_lines = []
    stack = []

    for raw_line in lines:
        if not raw_line.strip():
            continue

        line = raw_line.rstrip()
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()

        if stripped.startswith("#"):
            continue

        while stack and stack[-1][0] >= indent:
            stack.pop()

        if ":" not in stripped:
            continue

        key, _, value = stripped.partition(":")
        key = key.strip()
        value = value.strip()

        if value == "":
            stack.append((indent, key))
        else:
            prefix = ".".join([k for _, k in stack])
            full_key = f"{prefix}.{key}" if prefix else key
            flat_lines.append(f"{full_key}: {value}")

    if not flat_lines:
        return [f"FILE: {file_path}\n{content}"]

    chunks = []
    service_name = infer_service_name(file_path)
    current = [
        f"FILE: {file_path}",
        f"SERVICE: {service_name}",
        f"CONFIG_FILE: {os.path.basename(file_path)}",
        "YAML_FLAT_KEYS:"
    ]
    current_len = len(current[0]) + len(current[1]) + 2

    for line in flat_lines:
        if current_len + len(line) + 1 > CHUNK_SIZE and len(current) > 2:
            chunks.append("\n".join(current))
            current = [f"FILE: {file_path}", "YAML_FLAT_KEYS:"]
            current_len = len(current[0]) + len(current[1]) + 2

        current.append(line)
        current_len += len(line) + 1

    if len(current) > 2:
        chunks.append("\n".join(current))

    return chunks
