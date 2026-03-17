import os
import re
from bs4 import BeautifulSoup
from chunkers.common import normalize_text, sliding_chunks
from config import CHUNK_SIZE


def extract_html_sections(html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    body = soup.body if soup.body else soup
    text = body.get_text(separator="\n", strip=True)
    text = normalize_text(text)

    return chunk_markdown(text)


def chunk_markdown(content):
    content = normalize_text(content)
    lines = content.split("\n")

    chunks = []
    current = []

    h1 = ""
    h2 = ""
    h3 = ""

    def flush_block(block_lines, title_parts):
        block = "\n".join(block_lines).strip()
        if not block:
            return

        title = " > ".join([p for p in title_parts if p]).strip()
        if title:
            block = f"SECTION: {title}\n\n{block}"

        if len(block) <= CHUNK_SIZE:
            chunks.append(block)
        else:
            for part in sliding_chunks(block):
                chunks.append(part)

    for line in lines:
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            flush_block(current, [h1, h2, h3])
            current = [line]

            level = len(m.group(1))
            title = m.group(2).strip()

            if level == 1:
                h1, h2, h3 = title, "", ""
            elif level == 2:
                h2, h3 = title, ""
            elif level == 3:
                h3 = title
        else:
            current.append(line)

    flush_block(current, [h1, h2, h3])
    return chunks


def chunk_doc_file(file_path, content):
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".html":
        chunks = extract_html_sections(content)
    elif ext == ".md":
        chunks = chunk_markdown(content)
    else:
        chunks = sliding_chunks(normalize_text(content))

    titled = []
    for i, chunk in enumerate(chunks):
        titled.append(f"FILE: {file_path}\nDOC_CHUNK: {i}\n\n{chunk}")
    return titled
