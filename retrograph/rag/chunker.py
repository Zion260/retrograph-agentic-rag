"""Three-level parent-child chunking for the knowledge base.

document -> H2 section (parent) -> child passage (embedded & retrieved)

Child passages provide precise matches; the parent section is returned to the
agent as grounding context.  This is the same pattern used by production RAG
systems to balance recall and context completeness.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml
from langchain_core.documents import Document

FRONTMATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
H2 = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)


@dataclass
class KnowledgeDoc:
    id: str
    title: str
    category: str
    tags: list[str]
    product_ids: list[str]
    updated_at: str
    priority: int
    body: str
    path: str
    sections: list["Section"] = field(default_factory=list)


@dataclass
class Section:
    id: str
    doc_id: str
    title: str
    content: str
    order: int
    children: list[Document] = field(default_factory=list)

    @property
    def parent_text(self) -> str:
        return f"【{self.title}】\n{self.content}".strip()


def _split_long(text: str, max_chars: int = 320) -> list[str]:
    """Split a long paragraph on sentence boundaries, then hard-wrap."""
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[。！？；\n])", text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if current and len(current) + len(sentence) > max_chars:
            chunks.append(current.strip())
            current = sentence
        else:
            current += sentence
    if current.strip():
        chunks.append(current.strip())

    result: list[str] = []
    for chunk in chunks:
        if len(chunk) <= max_chars:
            result.append(chunk)
            continue
        for i in range(0, len(chunk), max_chars):
            result.append(chunk[i : i + max_chars])
    return result or [text[:max_chars]]


def _child_passages(section_text: str, max_chars: int = 320) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", section_text) if p.strip()]
    children: list[str] = []
    buffer = ""
    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if buffer:
                children.append(buffer.strip())
                buffer = ""
            children.extend(_split_long(paragraph, max_chars))
            continue
        if buffer and len(buffer) + len(paragraph) + 2 > max_chars:
            children.append(buffer.strip())
            buffer = paragraph
        else:
            buffer = f"{buffer}\n\n{paragraph}".strip()
    if buffer:
        children.append(buffer.strip())
    return children


def parse_document(path: Path) -> KnowledgeDoc:
    raw = path.read_text(encoding="utf-8")
    match = FRONTMATTER.match(raw)
    meta: dict[str, Any] = {}
    body = raw
    if match:
        meta = yaml.safe_load(match.group(1)) or {}
        body = raw[match.end() :]

    doc_id = str(meta.get("id") or path.stem)
    title_match = re.search(r"^#\s+(.+?)\s*$", body, re.MULTILINE)
    title = str(meta.get("title") or (title_match.group(1) if title_match else path.stem))
    if title_match:
        body = body.replace(title_match.group(0), "", 1).strip()

    tags = meta.get("tags") or []
    product_ids = meta.get("product_ids") or []
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",") if t.strip()]
    if isinstance(product_ids, str):
        product_ids = [p.strip() for p in product_ids.split(",") if p.strip()]

    doc = KnowledgeDoc(
        id=doc_id,
        title=title,
        category=str(meta.get("category") or "未分类"),
        tags=[str(t) for t in tags],
        product_ids=[str(p) for p in product_ids],
        updated_at=str(meta.get("updated_at") or ""),
        priority=int(meta.get("priority") or 50),
        body=body.strip(),
        path=str(path),
    )

    matches = list(H2.finditer(body))
    sections: list[Section] = []
    if not matches:
        section = Section(
            id=f"{doc_id}#s0",
            doc_id=doc_id,
            title=title,
            content=body.strip(),
            order=0,
        )
        sections.append(section)
    else:
        intro = body[: matches[0].start()].strip()
        if intro:
            sections.append(
                Section(
                    id=f"{doc_id}#s0",
                    doc_id=doc_id,
                    title="概述",
                    content=intro,
                    order=0,
                )
            )
        for index, found in enumerate(matches, start=1):
            start = found.end()
            end = matches[index].start() if index < len(matches) else len(body)
            section = Section(
                id=f"{doc_id}#s{index}",
                doc_id=doc_id,
                title=found.group(1).strip(),
                content=body[start:end].strip(),
                order=index,
            )
            sections.append(section)

    for section in sections:
        for child_index, passage in enumerate(_child_passages(section.content)):
            metadata = {
                "chunk_id": f"{section.id}#c{child_index}",
                "parent_id": section.id,
                "doc_id": doc.id,
                "title": doc.title,
                "section": section.title,
                "category": doc.category,
                "tags": doc.tags,
                "product_ids": doc.product_ids,
                "updated_at": doc.updated_at,
                "priority": doc.priority,
                "order": section.order,
                "chunk_index": child_index,
                "source": Path(doc.path).name,
                "parent_text": section.parent_text,
            }
            section.children.append(Document(page_content=passage, metadata=metadata))

    doc.sections = sections
    return doc


class KnowledgeBase:
    def __init__(self, docs: list[KnowledgeDoc], root: Path | str = "") -> None:
        self.docs = docs
        self.root = Path(root) if root else None
        self.by_id = {doc.id: doc for doc in docs}
        self.chunks: list[Document] = [
            child for doc in docs for section in doc.sections for child in section.children
        ]

    @classmethod
    def load(cls, directory: Path | str) -> "KnowledgeBase":
        root = Path(directory)
        if not root.exists():
            raise FileNotFoundError(f"知识库目录不存在: {root}")
        docs = [parse_document(path) for path in sorted(root.glob("*.md"))]
        if not docs:
            raise RuntimeError(f"知识库目录中没有 Markdown 文档: {root}")
        return cls(docs, root)

    def section(self, parent_id: str) -> Section | None:
        for doc in self.docs:
            for section in doc.sections:
                if section.id == parent_id:
                    return section
        return None

    def doc(self, doc_id: str) -> KnowledgeDoc | None:
        return self.by_id.get(doc_id)

    def stats(self) -> dict[str, int]:
        return {
            "documents": len(self.docs),
            "sections": sum(len(doc.sections) for doc in self.docs),
            "chunks": len(self.chunks),
        }

    def iter_metadata(self) -> Iterable[dict[str, Any]]:
        for chunk in self.chunks:
            yield chunk.metadata
