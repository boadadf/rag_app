import re
from chunkers.common import normalize_text, sliding_chunks
from config import CHUNK_SIZE


HEADER_SPLIT_LINES = 80
HEADER_OVERLAP_LINES = 12


def _ts_header_body_split(parts):
    """
    Given regex-split parts, try to treat the first line(s) of each part as a header
    (export class / const / function / createEffect / etc.) and the rest as body.
    """
    header_body = []
    for part in parts:
        lines = part.splitlines()
        if not lines:
            continue

        # Heuristic: first non-empty line is the header
        first_non_empty = 0
        while first_non_empty < len(lines) and not lines[first_non_empty].strip():
            first_non_empty += 1

        if first_non_empty >= len(lines):
            continue

        header_lines = lines[: first_non_empty + 1]
        body_lines = lines[first_non_empty + 1 :]

        header = "\n".join(header_lines).strip()
        body = "\n".join(body_lines).strip()

        if not body:
            # If no body, treat whole part as header+body in one piece
            header_body.append((header, ""))
        else:
            header_body.append((header, body))

    return header_body


def _append_ts_chunks(chunks, header, body, chunk_size):
    header = header.strip()
    body = (body or "").strip()

    if not header and not body:
        return

    if not body:
        # Only header; if short enough, keep as is, otherwise fallback to sliding_chunks
        full = header
        if len(full) <= chunk_size:
            chunks.append(full)
        else:
            chunks.extend(sliding_chunks(full))
        return

    full = f"{header}\n\n{body}"

    if len(full) <= chunk_size:
        chunks.append(full)
        return

    # Body is too large: split body into overlapping subparts, but repeat header each time
    body_lines = body.splitlines()
    start = 0

    while start < len(body_lines):
        end = min(start + HEADER_SPLIT_LINES, len(body_lines))
        body_part = "\n".join(body_lines[start:end]).strip()
        if body_part:
            chunk_text = f"{header}\n\n{body_part}"
            chunks.append(chunk_text)
        if end >= len(body_lines):
            break
        start = max(end - HEADER_OVERLAP_LINES, start + 1)


def chunk_typescript_file(content):
    content = normalize_text(content)

    # Split on typical TS/Angular structural constructs
    pattern = re.compile(
        r'(?=^\s*(export\s+)?class\s+\w+)|'
        r'(?=^\s*(export\s+)?interface\s+\w+)|'
        r'(?=^\s*(export\s+)?type\s+\w+\s*=)|'
        r'(?=^\s*(export\s+)?enum\s+\w+)|'
        r'(?=^\s*(export\s+)?function\s+\w+\s*\()|'
        r'(?=^\s*(export\s+)?const\s+\w+\s*=\s*\([^)]*\)\s*=>)|'
        r'(?=^\s*@Injectable\()|'
        r'(?=^\s*@Component\()',
        re.MULTILINE,
    )

    raw_parts = [p.strip() for p in pattern.split(content) if p and p.strip()]
    if not raw_parts:
        return sliding_chunks(content)

    header_bodies = _ts_header_body_split(raw_parts)
    chunks = []

    for header, body in header_bodies:
        _append_ts_chunks(chunks, header, body, CHUNK_SIZE)

    return chunks if chunks else sliding_chunks(content)
