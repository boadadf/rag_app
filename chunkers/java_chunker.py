import re
import javalang

from chunkers.common import normalize_text, sliding_chunks, safe_slice_by_lines


MAX_MEMBER_BODY_LINES = 80
MEMBER_OVERLAP_LINES = 12
MAX_SUMMARY_CHARS = 5000
MAX_MEMBER_CHARS = 7000


def split_identifier(name):
    if not name:
        return ""
    return re.sub(r'([a-z0-9])([A-Z])', r'\1 \2', name)


def strip_java_header_boilerplate(content):
    content = content.lstrip()

    if content.startswith("/*"):
        end = content.find("*/")
        if end != -1:
            after = content[end + 2:].lstrip()
            if (
                after.startswith("package ")
                or after.startswith("import ")
                or after.startswith("@")
                or after.startswith("public ")
                or after.startswith("class ")
                or after.startswith("interface ")
            ):
                content = after

    return content


def find_member_start(lines, member_line_1_based):
    i = member_line_1_based - 1
    start = i

    j = i - 1
    while j >= 0:
        s = lines[j].strip()

        if not s:
            start = j
            j -= 1
            continue

        if s.startswith("@"):
            start = j
            j -= 1
            continue

        if s.startswith("*") or s.startswith("/**") or s.startswith("*/"):
            start = j
            j -= 1
            continue

        break

    return start + 1


def _type_names(type_list):
    if not type_list:
        return []
    if not isinstance(type_list, list):
        type_list = [type_list]

    out = []
    for t in type_list:
        name = getattr(t, "name", None)
        if name:
            out.append(name)
    return out


def _method_signature(method):
    params = []
    for p in method.parameters:
        ptype = getattr(p.type, "name", "unknown")
        params.append(f"{ptype} {p.name}")
    return f"{method.name}({', '.join(params)})"


def _constructor_signature(class_name, ctor):
    params = []
    for p in ctor.parameters:
        ptype = getattr(p.type, "name", "unknown")
        params.append(f"{ptype} {p.name}")
    return f"{class_name}({', '.join(params)})"


def _append_summary_chunk(chunks, parts):
    text = "\n\n".join(p for p in parts if p and p.strip()).strip()
    if not text:
        return

    if len(text) <= MAX_SUMMARY_CHARS:
        chunks.append(text)
    else:
        lines = text.splitlines()
        start = 0
        while start < len(lines):
            end = min(start + 120, len(lines))
            part = "\n".join(lines[start:end]).strip()
            if part:
                chunks.append(part)
            if end >= len(lines):
                break
            start = max(end - 20, start + 1)


def _append_member_chunks(chunks, header_parts, body_text):
    header = "\n\n".join(p for p in header_parts if p and p.strip()).strip()
    body_text = body_text.strip()

    if not body_text:
        return

    combined = f"{header}\n\n{body_text}".strip()
    if len(combined) <= MAX_MEMBER_CHARS:
        chunks.append(combined)
        return

    body_lines = body_text.splitlines()
    start = 0

    while start < len(body_lines):
        end = min(start + MAX_MEMBER_BODY_LINES, len(body_lines))
        body_part = "\n".join(body_lines[start:end]).strip()
        if body_part:
            chunks.append(f"{header}\n\nBODY_PART_LINES: {start + 1}-{end}\n\n{body_part}")
        if end >= len(body_lines):
            break
        start = max(end - MEMBER_OVERLAP_LINES, start + 1)


def _extract_type_chunks(node, file_path, package_name, imports_text, lines, content):
    chunks = []

    type_name = node.name
    type_kind = "INTERFACE" if isinstance(node, javalang.tree.InterfaceDeclaration) else "CLASS"

    extends_names = _type_names(getattr(node, "extends", None))
    implements_names = _type_names(getattr(node, "implements", None))

    fields = []
    value_fields = []

    for field in getattr(node, "fields", []):
        field_type = getattr(field.type, "name", "unknown")
        ann_names = [a.name for a in getattr(field, "annotations", [])]

        for decl in field.declarators:
            field_line = field.position.line if field.position else None
            field_entry = f"{field_type} {decl.name}"
            if ann_names:
                field_entry = f"annotations={ann_names} | {field_entry}"
            fields.append(field_entry)

            if "Value" in ann_names:
                if field_line:
                    raw = safe_slice_by_lines(content, field_line, min(field_line + 3, len(lines)))
                    value_fields.append(raw)
                else:
                    value_fields.append(field_entry)

    sorted_methods = sorted(
        [m for m in getattr(node, "methods", []) if m.position],
        key=lambda m: m.position.line
    )
    method_signatures = [_method_signature(m) for m in sorted_methods]

    sorted_constructors = []
    constructor_signatures = []
    if type_kind == "CLASS":
        sorted_constructors = sorted(
            [c for c in getattr(node, "constructors", []) if c.position],
            key=lambda c: c.position.line
        )
        constructor_signatures = [_constructor_signature(type_name, c) for c in sorted_constructors]

    summary_parts = [
        f"FILE: {file_path}",
        f"PACKAGE: {package_name}",
        f"TYPE: {type_kind}",
        f"{type_kind}: {type_name}",
        f"{type_kind}_SPLIT: {split_identifier(type_name)}",
    ]

    if extends_names:
        summary_parts.append("EXTENDS:\n" + "\n".join(extends_names))
    if implements_names:
        summary_parts.append("IMPLEMENTS:\n" + "\n".join(implements_names))
    if imports_text:
        summary_parts.append("IMPORTS:\n" + imports_text)
    if fields:
        summary_parts.append("FIELDS:\n" + "\n".join(fields[:80]))
    if constructor_signatures:
        summary_parts.append("CONSTRUCTORS:\n" + "\n".join(constructor_signatures[:20]))
    if method_signatures:
        summary_parts.append("METHODS:\n" + "\n".join(method_signatures[:60]))
    if value_fields:
        summary_parts.append("VALUE_FIELDS:\n" + "\n\n".join(value_fields[:20]))

    _append_summary_chunk(chunks, summary_parts)

    members = []
    if type_kind == "CLASS":
        for c in sorted_constructors:
            members.append(("constructor", c.position.line, c))
    for m in sorted_methods:
        members.append(("method", m.position.line, m))
    members.sort(key=lambda x: x[1])

    for i, (member_type, _, member) in enumerate(members):
        start_line = find_member_start(lines, member.position.line)
        next_start = members[i + 1][1] if i + 1 < len(members) else None
        end_line = next_start - 1 if next_start else len(lines)

        raw_block = safe_slice_by_lines(content, start_line, end_line)
        if not raw_block.strip():
            continue

        header_parts = [
            f"FILE: {file_path}",
            f"PACKAGE: {package_name}",
            f"TYPE: {type_kind}",
            f"{type_kind}: {type_name}",
            f"{type_kind}_SPLIT: {split_identifier(type_name)}",
        ]

        if member_type == "constructor":
            signature = _constructor_signature(type_name, member)
            header_parts.append(f"CONSTRUCTOR: {signature}")
            header_parts.append(f"CONSTRUCTOR_SPLIT: {split_identifier(type_name)}")
        else:
            signature = _method_signature(member)
            header_parts.append(f"METHOD: {signature}")
            header_parts.append(f"METHOD_SPLIT: {split_identifier(member.name)}")

        if extends_names:
            header_parts.append("EXTENDS:\n" + "\n".join(extends_names))
        if implements_names:
            header_parts.append("IMPLEMENTS:\n" + "\n".join(implements_names))
        if value_fields:
            header_parts.append("RELATED_VALUE_FIELDS:\n" + "\n\n".join(value_fields[:8]))

        _append_member_chunks(chunks, header_parts, raw_block)

    return chunks


def extract_java_chunks(content, file_path):
    chunks = []
    content = strip_java_header_boilerplate(normalize_text(content))

    package_match = re.search(r'^\s*package\s+([a-zA-Z0-9_.]+)\s*;', content, re.MULTILINE)
    package_name = package_match.group(1) if package_match else ""

    imports = re.findall(r'^\s*import\s+([a-zA-Z0-9_.*]+)\s*;', content, re.MULTILINE)
    imports_text = "\n".join(f"import {imp};" for imp in imports[:20])

    try:
        tree = javalang.parse.parse(content)
    except Exception:
        return sliding_chunks(content)

    lines = content.splitlines()

    for _, node in tree.filter(javalang.tree.ClassDeclaration):
        chunks.extend(_extract_type_chunks(node, file_path, package_name, imports_text, lines, content))

    for _, node in tree.filter(javalang.tree.InterfaceDeclaration):
        chunks.extend(_extract_type_chunks(node, file_path, package_name, imports_text, lines, content))

    seen = set()
    deduped = []
    for c in chunks:
        c = c.strip()
        if c and c not in seen:
            seen.add(c)
            deduped.append(c)

    return deduped if deduped else sliding_chunks(content)
