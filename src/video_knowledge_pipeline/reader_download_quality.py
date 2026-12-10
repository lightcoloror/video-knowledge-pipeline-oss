"""Validate the reader artifacts before an export can become the current download."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from markdown_it import MarkdownIt

_INTERNAL_SECTION = re.compile(
    r"^#{1,6}\s+(?:\d+[.、]\s*)?(?:严格验收记录|静默配置终态|生产安全红线|"
    r"关键边界条件与生产安全红线|待复核点与安全防注入核查|技术分镜详情)", re.M
)
_INTERNAL_FIELD = re.compile(
    r"^(?:[-*]\s+)?(?:模型|证据输入|防注入审计|生成方式|输入版本|silent_segment|"
    r"deictic_resolutions)\s*[：:]|^\s*>\s*VKP review-required", re.M
)
_EMBEDDED_PREVIEW = re.compile(r"^!\[[^\n]*\]\(data:image/[^)\n]+\)\s*$", re.M)


def reader_markdown_without_embedded_images(markdown: str) -> str:
    """Keep standalone Markdown small; PDF and online reading retain the pictures."""
    return _EMBEDDED_PREVIEW.sub("", markdown)


def _compare_text(value: str) -> str:
    return re.sub(r"\W+", "", unicodedata.normalize("NFKC", value))


def _visible_blocks(markdown: str) -> tuple[list[str], set[str]]:
    blocks: list[str] = []
    headings: set[str] = set()
    previous = None
    for token in MarkdownIt("commonmark", {"html": False}).enable("table").parse(markdown):
        if token.type == "inline":
            visible = "".join(child.content for child in token.children or []
                              if child.type in {"text", "code_inline"})
            value = _compare_text(visible)
            if value:
                blocks.append(value)
                if previous == "heading_open":
                    headings.add(value)
        previous = token.type
    return blocks, headings


def validate_reader_download(path: Path, markdown: str) -> dict:
    """Validate exact Markdown and probe actual PDF text, pages and content anchors."""
    if _INTERNAL_SECTION.search(markdown) or _INTERNAL_FIELD.search(markdown):
        raise ValueError("reader_download_contains_internal_fields")
    expected, headings = _visible_blocks(markdown)
    if len(expected) < 2 or "\ufffd" in markdown:
        raise ValueError("reader_download_missing_readable_content")
    if path.suffix == ".md":
        exported = path.read_text(encoding="utf-8")
        if exported != markdown.replace("\r\n", "\n") or re.search(r"\]\(\s*data:image/", exported, re.I):
            raise ValueError("reader_markdown_changed_or_embeds_image_data")
        return {"format": "md", "status": "passed", "text_blocks": len(expected)}

    if path.suffix != ".pdf":
        raise ValueError("unsupported_reader_download")
    import fitz

    with fitz.open(path) as document:
        if not document.is_pdf or document.page_count == 0:
            raise ValueError("reader_pdf_has_no_pages")
        pages = []
        for page in document:
            text = page.get_text()
            if "\ufffd" in text or "\x00" in text:
                raise ValueError("reader_pdf_contains_unreadable_text")
            lines = []
            for block in page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)["blocks"]:
                for line in block.get("lines", []):
                    content = _compare_text("".join(span["text"] for span in line["spans"]))
                    if content:
                        lines.append((content, line["bbox"][1]))
            images = page.get_image_info()
            if not lines and not images:
                raise ValueError("reader_pdf_contains_blank_page")
            if lines and lines[-1][0] in headings and not any(
                    image["bbox"][1] >= lines[-1][1] for image in images):
                # A last-line heading with no following body is a pagination error,
                # even if extraction otherwise finds every expected text block.
                raise ValueError("reader_pdf_orphan_heading")
            pages.append("".join(line for line, _ in lines))
        actual = "".join(pages)
        for block in expected:
            if block not in actual:
                raise ValueError("reader_pdf_missing_text_block")
        return {"format": "pdf", "status": "passed", "pages": document.page_count,
                "text_blocks": len(expected)}
