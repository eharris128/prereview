"""PDF text extraction, shared by ingest (the paper) and verify (cited papers).

PDFium (via pypdfium2) rather than pypdf: on a real two-column AAAI paper pypdf ran
words together throughout ("attackeractivityisrecorded", "andReiter,M.K.2007"),
192 such tokens against 1 for PDFium. That garbled the claim sentences sent for
verification and failed the bibliography sanity check that drops any parsed
reference whose text is not found in the source, so a real reference went missing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

# PDFium's marker for a line-break hyphen it has already joined across the break:
# "evalu￾ation" is "evaluation". Dropping it rejoins the word.
_SOFT_HYPHEN_MARK = "￾"


def _normalize(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").replace(_SOFT_HYPHEN_MARK, "")


def _pdfium_pages(source: Union[Path, bytes]) -> list[str]:
    """Raw per-page text from PDFium; ``""`` for any page it cannot read."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(source) if isinstance(source, Path) else source)
    try:
        pages: list[str] = []
        for i in range(len(doc)):
            try:
                page = doc[i]
                textpage = page.get_textpage()
                pages.append(textpage.get_text_range() or "")
                textpage.close()
                page.close()
            except Exception:
                pages.append("")
        return pages
    finally:
        doc.close()


def pdf_page_texts(source: Union[Path, bytes]) -> list[str]:
    """Per-page text, normalized. The list length is always the page count."""
    return [_normalize(t) for t in _pdfium_pages(source)]


def pdf_text(source: Union[Path, bytes]) -> str:
    """All pages joined with newlines."""
    return "\n".join(pdf_page_texts(source))
