from functools import lru_cache
from typing import Dict, List, Optional, Set, Tuple

from tree_sitter import Node, Parser
from tree_sitter_language_pack import get_language

from app.config.settings import settings
from app.services.ingestion.chunking.base import (
    estimate_tokens,
    make_chunk_record,
    recursive_split_text,
)


# AST node types representing standalone functions/methods across languages
FUNCTION_NODE_TYPES: Set[str] = {
    "function_definition",
    "async_function_definition",
    "function_declaration",
    "generator_function_declaration",
    "method_definition",
    "method_declaration",
    "constructor_declaration",
    "function_item",
    "singleton_method",
    "method",
}

# AST node types representing classes, structs, interfaces, or namespaces/impls
CLASS_NODE_TYPES: Set[str] = {
    "class_definition",
    "class_declaration",
    "abstract_class_declaration",
    "interface_declaration",
    "enum_declaration",
    "record_declaration",
    "struct_specifier",
    "class_specifier",
    "struct_item",
    "enum_item",
    "trait_item",
    "impl_item",
    "module",
}

# Wrapper nodes that decorate or export a child declaration (keep wrapper text attached)
WRAPPER_NODE_TYPES: Set[str] = {
    "decorated_definition",
    "export_statement",
}

# Container nodes whose children represent top-level declarations
CONTAINER_NODE_TYPES: Set[str] = {
    "module",
    "program",
    "translation_unit",
    "compilation_unit",
    "namespace_definition",
    "declaration_list",
    "php_tag",
}

# Node types representing class/struct body blocks
CLASS_BODY_NODE_TYPES: Set[str] = {
    "block",
    "class_body",
    "declaration_list",
    "field_declaration_list",
    "interface_body",
    "enum_body",
    "body_statement",
}

HTML_SECTION_TAGS: Set[str] = {
    "head",
    "header",
    "nav",
    "main",
    "section",
    "article",
    "aside",
    "form",
    "script",
    "style",
    "footer",
    "table",
}


@lru_cache(maxsize=32)
def _get_parser(language: str) -> Optional[Parser]:
    """Return a cached Tree-sitter Parser for `language`, or None if unavailable."""
    try:
        lang_obj = get_language(language)
        return Parser(lang_obj)
    except Exception as exc:
        print(f"Tree-sitter parser unavailable for '{language}': {exc}")
        return None


def _node_text(source_bytes: bytes, node: Node) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _extract_identifier(source_bytes: bytes, node: Node) -> Optional[str]:
    """Best-effort extraction of the declared symbol name from an AST node."""
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return _node_text(source_bytes, name_node).strip()

    declarator = node.child_by_field_name("declarator")
    if declarator is not None:
        inner = _extract_identifier(source_bytes, declarator)
        if inner:
            return inner
        text = _node_text(source_bytes, declarator).split("(")[0].strip()
        if text:
            return text

    for child in node.children:
        if child.type in {"identifier", "type_identifier", "property_identifier", "name"}:
            return _node_text(source_bytes, child).strip()

    return None


def _unwrap_declaration(source_bytes: bytes, node: Node) -> Tuple[Node, Optional[str]]:
    """
    Unwrap `decorated_definition` / `export_statement` or arrow-function
    variable declarations (`const Foo = () => {}`) while preserving the outer span.
    """
    current = node
    while current.type in WRAPPER_NODE_TYPES:
        declaration = current.child_by_field_name("declaration") or current.child_by_field_name("definition")
        if declaration is None:
            for child in current.children:
                if child.type in FUNCTION_NODE_TYPES | CLASS_NODE_TYPES | {
                    "lexical_declaration",
                    "variable_declaration",
                }:
                    declaration = child
                    break
        if declaration is None:
            break
        current = declaration

    if current.type in {"lexical_declaration", "variable_declaration"}:
        for child in current.children:
            if child.type == "variable_declarator":
                value = child.child_by_field_name("value")
                if value is not None and value.type in {"arrow_function", "function_expression", "function"}:
                    name_node = child.child_by_field_name("name")
                    name = _node_text(source_bytes, name_node).strip() if name_node else "anonymous"
                    return value, name

    return current, _extract_identifier(source_bytes, current)


def _split_oversized_chunk(
    *,
    file_path: str,
    name: str,
    chunk_type: str,
    language: str,
    text: str,
    max_tokens: int,
) -> List[dict]:
    if estimate_tokens(text) <= max_tokens:
        return [
            make_chunk_record(
                file_path=file_path,
                name=name,
                chunk_type=chunk_type,
                language=language,
                content=text,
            )
        ]

    header = f"# File: {file_path} | {chunk_type}: {name}\n"
    sub_budget = max(128, max_tokens - estimate_tokens(header))
    parts = recursive_split_text(
        text,
        max_tokens=sub_budget,
        overlap_tokens=60,
        separators=("\n\n", "\n", " "),
    )

    total = len(parts)
    chunks: List[dict] = []
    for idx, part in enumerate(parts, start=1):
        part_name = f"{name} (part {idx}/{total})" if total > 1 else name
        content = f"{header}{part}" if total > 1 else part
        chunks.append(
            make_chunk_record(
                file_path=file_path,
                name=part_name,
                chunk_type=chunk_type,
                language=language,
                content=content,
            )
        )
    return chunks


def _chunk_large_class(
    *,
    source_bytes: bytes,
    outer_node: Node,
    class_node: Node,
    class_name: str,
    file_path: str,
    language: str,
    max_tokens: int,
) -> List[dict]:
    """
    Split an oversized class into a class header/fields chunk plus individual
    `ClassName.method_name` chunks without duplicating method bodies.
    """
    body_node: Optional[Node] = class_node.child_by_field_name("body")
    if body_node is None:
        for child in class_node.children:
            if child.type in CLASS_BODY_NODE_TYPES:
                body_node = child
                break

    if body_node is None:
        return _split_oversized_chunk(
            file_path=file_path,
            name=class_name,
            chunk_type="class",
            language=language,
            text=_node_text(source_bytes, outer_node),
            max_tokens=max_tokens,
        )

    method_nodes: List[Tuple[Node, Node, str]] = []
    header_parts: List[str] = []

    prefix = source_bytes[outer_node.start_byte : body_node.start_byte].decode(
        "utf-8", errors="replace"
    ).rstrip()
    if prefix:
        header_parts.append(prefix)

    for child in body_node.children:
        unwrapped, sym_name = _unwrap_declaration(source_bytes, child)
        if unwrapped.type in FUNCTION_NODE_TYPES:
            method_name = f"{class_name}.{sym_name or 'method'}"
            method_nodes.append((child, unwrapped, method_name))
        elif child.type not in {"{", "}"}:
            member_text = _node_text(source_bytes, child).strip()
            if member_text:
                header_parts.append(member_text)

    if not method_nodes:
        return _split_oversized_chunk(
            file_path=file_path,
            name=class_name,
            chunk_type="class",
            language=language,
            text=_node_text(source_bytes, outer_node),
            max_tokens=max_tokens,
        )

    chunks: List[dict] = []
    header_text = "\n".join(header_parts).strip()
    if header_text:
        chunks.extend(
            _split_oversized_chunk(
                file_path=file_path,
                name=f"{class_name} (overview)",
                chunk_type="class",
                language=language,
                text=header_text,
                max_tokens=max_tokens,
            )
        )

    for outer_method, _, method_name in method_nodes:
        method_text = _node_text(source_bytes, outer_method).strip()
        if not method_text:
            continue
        chunks.extend(
            _split_oversized_chunk(
                file_path=file_path,
                name=method_name,
                chunk_type="method",
                language=language,
                text=method_text,
                max_tokens=max_tokens,
            )
        )

    return chunks


def _chunk_html(
    source_bytes: bytes,
    root: Node,
    file_path: str,
    file_name: str,
    max_tokens: int,
) -> List[dict]:
    sections: List[Tuple[str, str]] = []

    def _collect(node: Node):
        for child in node.children:
            if child.type == "element":
                tag_name = "element"
                start_tag = child.child(0)
                if start_tag is not None:
                    for sub in start_tag.children:
                        if sub.type == "tag_name":
                            tag_name = _node_text(source_bytes, sub).lower()
                            break
                text = _node_text(source_bytes, child).strip()
                if not text:
                    continue
                if tag_name == "html" or (tag_name == "body" and estimate_tokens(text) > max_tokens):
                    _collect(child)
                elif tag_name in HTML_SECTION_TAGS or estimate_tokens(text) <= max_tokens:
                    sections.append((f"{file_name} <{tag_name}>", text))
                else:
                    _collect(child)
            elif child.is_named:
                text = _node_text(source_bytes, child).strip()
                if text:
                    sections.append((file_name, text))

    _collect(root)
    if not sections:
        return []

    chunks: List[dict] = []
    buffer_texts: List[str] = []
    buffer_names: List[str] = []
    buffer_tokens = 0

    def _flush():
        if not buffer_texts:
            return
        combined = "\n\n".join(buffer_texts)
        label = buffer_names[0] if len(buffer_names) == 1 else f"{file_name} (sections)"
        chunks.extend(
            _split_oversized_chunk(
                file_path=file_path,
                name=label,
                chunk_type="code",
                language="html",
                text=combined,
                max_tokens=max_tokens,
            )
        )
        buffer_texts.clear()
        buffer_names.clear()

    for label, text in sections:
        tok = estimate_tokens(text)
        if tok > max_tokens:
            _flush()
            buffer_tokens = 0
            chunks.extend(
                _split_oversized_chunk(
                    file_path=file_path,
                    name=label,
                    chunk_type="code",
                    language="html",
                    text=text,
                    max_tokens=max_tokens,
                )
            )
            continue

        if buffer_texts and buffer_tokens + tok > max_tokens:
            _flush()
            buffer_tokens = 0

        buffer_texts.append(text)
        buffer_names.append(label)
        buffer_tokens += tok

    _flush()
    return chunks


def _chunk_css(
    source_bytes: bytes,
    root: Node,
    file_path: str,
    file_name: str,
    max_tokens: int,
) -> List[dict]:
    chunks: List[dict] = []
    buffer_rules: List[str] = []
    buffer_tokens = 0
    group_idx = 1

    def _flush():
        nonlocal group_idx
        if not buffer_rules:
            return
        combined = "\n\n".join(buffer_rules)
        chunks.extend(
            _split_oversized_chunk(
                file_path=file_path,
                name=f"{file_name} (rules #{group_idx})",
                chunk_type="code",
                language="css",
                text=combined,
                max_tokens=max_tokens,
            )
        )
        group_idx += 1
        buffer_rules.clear()

    for child in root.children:
        if not child.is_named:
            continue
        text = _node_text(source_bytes, child).strip()
        if not text:
            continue
        tok = estimate_tokens(text)
        if tok > max_tokens:
            _flush()
            buffer_tokens = 0
            chunks.extend(
                _split_oversized_chunk(
                    file_path=file_path,
                    name=f"{file_name} ({child.type})",
                    chunk_type="code",
                    language="css",
                    text=text,
                    max_tokens=max_tokens,
                )
            )
            continue

        if buffer_rules and buffer_tokens + tok > max_tokens:
            _flush()
            buffer_tokens = 0

        buffer_rules.append(text)
        buffer_tokens += tok

    _flush()
    return chunks


def _walk_top_level_nodes(
    source_bytes: bytes,
    node: Node,
    *,
    file_path: str,
    file_name: str,
    language: str,
    max_tokens: int,
    module_parts: List[str],
    chunks: List[dict],
):
    for child in node.children:
        if not child.is_named and child.type not in {"comment"}:
            continue

        if child.type in CONTAINER_NODE_TYPES and child.type != "module":
            _walk_top_level_nodes(
                source_bytes,
                child,
                file_path=file_path,
                file_name=file_name,
                language=language,
                max_tokens=max_tokens,
                module_parts=module_parts,
                chunks=chunks,
            )
            continue

        unwrapped, sym_name = _unwrap_declaration(source_bytes, child)
        outer_text = _node_text(source_bytes, child).strip()
        if not outer_text:
            continue

        if unwrapped.type in FUNCTION_NODE_TYPES:
            chunks.extend(
                _split_oversized_chunk(
                    file_path=file_path,
                    name=sym_name or "anonymous_function",
                    chunk_type="function",
                    language=language,
                    text=outer_text,
                    max_tokens=max_tokens,
                )
            )
        elif unwrapped.type in CLASS_NODE_TYPES:
            class_name = sym_name or "AnonymousClass"
            if estimate_tokens(outer_text) <= max_tokens:
                chunks.append(
                    make_chunk_record(
                        file_path=file_path,
                        name=class_name,
                        chunk_type="class",
                        language=language,
                        content=outer_text,
                    )
                )
            else:
                chunks.extend(
                    _chunk_large_class(
                        source_bytes=source_bytes,
                        outer_node=child,
                        class_node=unwrapped,
                        class_name=class_name,
                        file_path=file_path,
                        language=language,
                        max_tokens=max_tokens,
                    )
                )
        else:
            module_parts.append(outer_text)


def chunk_code_file(
    *,
    file_path: str,
    file_name: str,
    content: str,
    language: str,
    max_tokens: int | None = None,
) -> List[dict]:
    """
    Chunk a source code file using Tree-sitter AST structure, falling back to
    recursive context-preserving splitting if parsing fails or produces no nodes.
    """
    if not content.strip():
        return []

    budget = max_tokens or settings.CODE_CHUNK_MAX_TOKENS
    parser = _get_parser(language)

    if parser is None:
        return _split_oversized_chunk(
            file_path=file_path,
            name=file_name,
            chunk_type="code",
            language=language,
            text=content.strip(),
            max_tokens=budget,
        )

    source_bytes = content.encode("utf-8")
    tree = parser.parse(source_bytes)
    root = tree.root_node

    if language == "html":
        html_chunks = _chunk_html(source_bytes, root, file_path, file_name, budget)
        if html_chunks:
            return html_chunks

    if language == "css":
        css_chunks = _chunk_css(source_bytes, root, file_path, file_name, budget)
        if css_chunks:
            return css_chunks

    module_parts: List[str] = []
    chunks: List[dict] = []

    _walk_top_level_nodes(
        source_bytes,
        root,
        file_path=file_path,
        file_name=file_name,
        language=language,
        max_tokens=budget,
        module_parts=module_parts,
        chunks=chunks,
    )

    module_text = "\n".join(module_parts).strip()
    if module_text:
        module_chunks = _split_oversized_chunk(
            file_path=file_path,
            name=f"{file_name} (module)",
            chunk_type="module",
            language=language,
            text=module_text,
            max_tokens=budget,
        )
        chunks = module_chunks + chunks

    if not chunks:
        return _split_oversized_chunk(
            file_path=file_path,
            name=file_name,
            chunk_type="code",
            language=language,
            text=content.strip(),
            max_tokens=budget,
        )

    return chunks
