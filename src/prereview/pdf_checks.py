"""Venue-independent submission checks that run on every PDF.

Unlike :mod:`venue_rules`, nothing here depends on a venue's facts: an unfinished
title, a font the press cannot render, or a leftover ``??`` is a problem anywhere.
All findings are warnings except where a check is unambiguous; nothing here
changes the exit code unless ``--gate`` is passed and a blocker is found.
"""

from __future__ import annotations

import ctypes
import re
from pathlib import Path
from typing import Optional

from .models import SubmissionFinding, SubmissionFindingKind, SubmissionSeverity

_Kind = SubmissionFindingKind
_Sev = SubmissionSeverity

# Titles that are really a file or project name: "main", "draft", "dfir-agents".
_FILENAME_TITLES = {"main", "paper", "draft", "untitled", "title", "manuscript", "submission"}
_SLUG_RE = re.compile(r"^[a-z0-9]+(?:[-_.][a-z0-9]+)+$")


def check_working_title(title: Optional[str]) -> list[SubmissionFinding]:
    """Warn when the title reads as a file or working name rather than a title.

    The case that motivated it: a paper about to be submitted still had
    ``\\title{dfir-agents}``. A real title has words separated by spaces.
    """
    t = (title or "").strip()
    if not t:
        return []
    # The slug test runs on the title as written: titles are capitalized
    # ("Self-Attention"), file and project names usually are not ("dfir-agents").
    if t.lower() in _FILENAME_TITLES or _SLUG_RE.match(t):
        return [
            SubmissionFinding(
                kind=_Kind.WORKING_TITLE,
                severity=_Sev.WARNING,
                detail=(
                    "the title looks like a file or working name, not a title — "
                    "set the real title before submitting"
                ),
                evidence=t,
            )
        ]
    return []


# Rendered leftovers: undefined references and citations, and draft markers.
_LEFTOVER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "undefined reference (\"??\")",
        re.compile(
            r"\b(?:Fig(?:ure)?s?|Tables?|Sec(?:tion)?s?|Eqs?|Equations?|Appendix|Algorithms?|"
            r"Listings?|Theorems?|Lemmas?)\.?\s*\?\?"
        ),
    ),
    ("undefined citation (\"[?]\")", re.compile(r"\[\?(?:,\s*\?)*\]")),
    ("draft marker", re.compile(r"\[(?:TBD|TODO|TK|XXX|FIXME|CITE|REF)\]|\b(?:TODO|FIXME|XXX):")),
)


def check_leftovers(body: str) -> list[SubmissionFinding]:
    """Rendered text that a finished paper should not contain."""
    findings: list[SubmissionFinding] = []
    for label, pattern in _LEFTOVER_PATTERNS:
        hits = [m for m in pattern.finditer(body)]
        if not hits:
            continue
        m = hits[0]
        context = re.sub(r"\s+", " ", body[max(0, m.start() - 60) : m.end() + 40]).strip()
        findings.append(
            SubmissionFinding(
                kind=_Kind.LEFTOVER_MARKER,
                severity=_Sev.WARNING,
                detail=(
                    f"{len(hits)} {label}{'s' if len(hits) != 1 else ''} in the PDF text — "
                    "fix before submitting (first shown)"
                ),
                evidence=context,
            )
        )
    return findings


# ---------------------------------------------------------------------------
# PDFium-backed checks


def _font_name(font) -> str:
    import pypdfium2.raw as raw

    n = raw.FPDFFont_GetBaseFontName(font, None, 0)
    if n <= 0:
        return "(unnamed)"
    buf = ctypes.create_string_buffer(n)
    raw.FPDFFont_GetBaseFontName(font, buf, n)
    return buf.value.decode("latin-1", errors="replace") or "(unnamed)"


def pdf_fonts(pdf_path: Path) -> dict[str, bool]:
    """Every font used by a text object (including inside figures), name → embedded."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    fonts: dict[str, bool] = {}

    def walk(count, get) -> None:
        for i in range(count()):
            obj = get(i)
            kind = raw.FPDFPageObj_GetType(obj)
            if kind == raw.FPDF_PAGEOBJ_TEXT:
                font = raw.FPDFTextObj_GetFont(obj)
                if font:
                    name = _font_name(font)
                    fonts[name] = fonts.get(name, True) and bool(raw.FPDFFont_GetIsEmbedded(font))
            elif kind == raw.FPDF_PAGEOBJ_FORM:
                walk(
                    lambda o=obj: raw.FPDFFormObj_CountObjects(o),
                    lambda j, o=obj: raw.FPDFFormObj_GetObject(o, j),
                )

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        for i in range(len(doc)):
            page = doc[i]
            walk(
                lambda p=page: raw.FPDFPage_CountObjects(p.raw),
                lambda j, p=page: raw.FPDFPage_GetObject(p.raw, j),
            )
            page.close()
    finally:
        doc.close()
    return fonts


def pdf_page_sizes(pdf_path: Path) -> list[tuple[float, float]]:
    """(width, height) in points for every page."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        return [tuple(doc[i].get_size()) for i in range(len(doc))]  # type: ignore[misc]
    finally:
        doc.close()


def check_fonts_embedded(fonts: dict[str, bool]) -> list[SubmissionFinding]:
    missing = sorted(name for name, embedded in fonts.items() if not embedded)
    if not missing:
        return []
    return [
        SubmissionFinding(
            kind=_Kind.UNEMBEDDED_FONT,
            severity=_Sev.WARNING,
            detail=(
                f"{len(missing)} font{'s are' if len(missing) != 1 else ' is'} not embedded; "
                "most venues require every font embedded (check figures exported from "
                "plotting tools first)"
            ),
            evidence=", ".join(missing[:8]) + (" …" if len(missing) > 8 else ""),
        )
    ]


def audit_pdf_generic(
    pdf_path: Path, *, title: Optional[str], body: str
) -> list[SubmissionFinding]:
    """Every venue-independent PDF check. A PDFium failure skips the font check
    rather than failing the run."""
    findings = check_working_title(title)
    try:
        findings += check_fonts_embedded(pdf_fonts(pdf_path))
    except Exception:
        pass
    findings += check_leftovers(body)
    return findings
