"""Unit tests for prereview.ingest.

The LLM bibliography parse is mocked. Real PDF extraction is exercised in the
end-to-end tests with fixture PDFs in tests/fixtures/.
"""

from __future__ import annotations

from pathlib import Path

from prereview import pdf_text
import pytest

from prereview import ingest
from prereview.ingest import (
    _expand_numeric_range,
    extract_text,
    find_abstract,
    find_citations,
    find_references_start_page,
    guess_title,
    ingest_pdf,
    page_texts,
    parse_references,
    split_at_references,
)
from prereview.models import Reference


def _fake_pages(monkeypatch, page_list: list[str]) -> None:
    """Stand in for PDFium so per-page extraction runs without a binary fixture.

    ``_pdfium_pages`` returns raw per-page text; normalization still runs on top.
    """
    monkeypatch.setattr(pdf_text, "_pdfium_pages", lambda source: list(page_list))


def test_split_at_references_picks_last_header():
    text = (
        "Introduction\nWe cite References A.\n"
        "Methods\n...\n"
        "References\n[1] First entry.\n[2] Second.\n"
    )
    body, refs = split_at_references(text)
    assert "[1] First entry." in refs
    assert "Methods" in body
    assert "[1] First entry." not in body


def test_split_at_references_no_header():
    text = "Just a body.\nNo refs."
    body, refs = split_at_references(text)
    assert body == text
    assert refs == ""


def test_guess_title_picks_first_real_line():
    text = "\n\n  An Interesting Paper Title  \nAlice Smith, Bob Jones\nAbstract"
    assert guess_title(text) == "An Interesting Paper Title"


def test_find_abstract():
    text = (
        "Title\n"
        "Authors\n"
        "Abstract\n"
        "We propose a new method for doing things. It works well.\n"
        "1. Introduction\n"
        "Let us begin."
    )
    a = find_abstract(text)
    assert a is not None
    assert "new method" in a


def test_expand_numeric_range():
    assert _expand_numeric_range("1") == ["1"]
    assert _expand_numeric_range("1, 2, 3") == ["1", "2", "3"]
    assert _expand_numeric_range("1, 5–7") == ["1", "5", "6", "7"]
    assert _expand_numeric_range("1-3, 9") == ["1", "2", "3", "9"]


def _ref(ref_id: str, surname: str, year: int) -> Reference:
    return Reference(
        ref_id=ref_id,
        raw_text=f"{surname} ({year})",
        authors=[f"{surname}, A."],
        title="Some title",
        year=year,
    )


def test_find_citations_numeric():
    refs = {"1": _ref("1", "Smith", 2023), "2": _ref("2", "Jones", 2022)}
    body = "We base this on prior work [1] and follow-ups [1, 2]. Other things happen."
    cites = find_citations(body, refs, fmt="numeric")
    assert {c.ref_id for c in cites} == {"1", "2"}
    assert all("[1]" in c.sentence or "[1, 2]" in c.sentence for c in cites)


def test_find_citations_author_year_paren():
    refs = {"Smith2023": _ref("Smith2023", "Smith", 2023), "Jones2022": _ref("Jones2022", "Jones", 2022)}
    body = "We follow prior work (Smith, 2023) and (Jones, 2022). Some unrelated text."
    cites = find_citations(body, refs, fmt="author-year")
    assert {c.ref_id for c in cites} == {"Smith2023", "Jones2022"}


def test_find_citations_author_year_inline():
    refs = {"Smith2023": _ref("Smith2023", "Smith", 2023)}
    body = "Smith (2023) showed that things happen."
    cites = find_citations(body, refs, fmt="author-year")
    assert any(c.ref_id == "Smith2023" for c in cites)


def test_find_citations_author_year_etal():
    refs = {"Smith2023": _ref("Smith2023", "Smith", 2023)}
    body = "Recent work (Smith et al., 2023) makes the case."
    cites = find_citations(body, refs, fmt="author-year")
    assert any(c.ref_id == "Smith2023" for c in cites)


@pytest.mark.asyncio
async def test_parse_references_uses_llm(monkeypatch):
    refs_section = (
        "[1] Alice Smith and Bob Jones. A Toy Paper. Toy Journal, 2023.\n"
        "[2] Alice Smith. Another Paper. arXiv:2401.12345, 2024.\n"
    )

    async def fake_json(*, model, user, system=None, temperature=0.0, max_tokens=8192, verbose=False):
        return {
            "format": "numeric",
            "refs": [
                {
                    "ref_id": "1",
                    "raw_text": "[1] Alice Smith and Bob Jones. A Toy Paper. Toy Journal, 2023.",
                    "authors": ["Alice Smith", "Bob Jones"],
                    "title": "A Toy Paper",
                    "year": 2023,
                    "venue": "Toy Journal",
                    "doi": None,
                    "arxiv_id": None,
                    "url": None,
                },
                {
                    "ref_id": "2",
                    "raw_text": "[2] Alice Smith. Another Paper. arXiv:2401.12345, 2024.",
                    "authors": ["Alice Smith"],
                    "title": "Another Paper",
                    "year": 2024,
                    "venue": None,
                    "doi": None,
                    "arxiv_id": "2401.12345",
                    "url": None,
                },
            ],
        }

    monkeypatch.setattr(ingest, "acompletion_json", fake_json)

    fmt, refs = await parse_references(refs_section, model="anthropic/claude-sonnet-4-6")
    assert fmt == "numeric"
    assert "1" in refs and "2" in refs
    assert refs["1"].title == "A Toy Paper"
    assert refs["2"].arxiv_id == "2401.12345"


@pytest.mark.asyncio
async def test_parse_references_drops_hallucinated_entries(monkeypatch):
    refs_section = "[1] Real entry.\n"

    async def fake_json(**_):
        return {
            "format": "numeric",
            "refs": [
                {
                    "ref_id": "1",
                    "raw_text": "[1] Real entry.",
                    "authors": [],
                    "title": "Real",
                    "year": 2023,
                },
                {
                    "ref_id": "2",
                    "raw_text": "[2] Fabricated entry that's not in the source.",
                    "authors": [],
                    "title": "Fake",
                    "year": 2023,
                },
            ],
        }

    monkeypatch.setattr(ingest, "acompletion_json", fake_json)
    fmt, refs = await parse_references(refs_section, model="anthropic/claude-sonnet-4-6")
    assert "1" in refs
    assert "2" not in refs  # hallucinated entry was dropped


@pytest.mark.asyncio
async def test_parse_references_keeps_a_ref_despite_spacing_and_quote_differences(monkeypatch):
    """Kral2012 was dropped from a real run: the extractor ran words together while
    the LLM's copy was spaced, and apostrophes differed. Same characters, so keep it."""
    refs_section = "Kral,P.2012. TheIncident Handler’s Handbook. Giac gcih gold paper.\n"

    async def fake_json(**kw):
        return {"format": "author-year", "refs": [{
            "ref_id": "Kral2012",
            "raw_text": "Kral, P. 2012. The Incident Handler's Handbook. Giac gcih gold paper.",
            "title": "The Incident Handler's Handbook", "authors": ["P. Kral"], "year": 2012,
        }]}

    monkeypatch.setattr(ingest, "acompletion_json", fake_json)
    _, refs = await parse_references(refs_section, model="anthropic/claude-sonnet-4-6")
    assert "Kral2012" in refs


@pytest.mark.asyncio
async def test_parse_references_empty_input(monkeypatch):
    fmt, refs = await parse_references("", model="anthropic/claude-sonnet-4-6")
    assert refs == {}


# ---------------------------------------------------------------------------
# U1: per-page extraction + references-start-page detection


def test_page_texts_preserves_page_boundaries(monkeypatch):
    pages = ["Page one body.", "Page two body.", "References\n[1] A. Author. Title. 2020."]
    _fake_pages(monkeypatch, pages)
    got = page_texts(Path("dummy.pdf"))
    assert got == pages
    assert len(got) == 3  # page_count derives from the list length


def test_extract_text_delegates_and_cleans(monkeypatch):
    # extract_text must keep its single-string contract: join pages + unwrap
    # line-break hyphens.
    pages = ["neural-\nnetwork", "second page"]
    _fake_pages(monkeypatch, pages)
    text = extract_text(Path("dummy.pdf"))
    assert "neuralnetwork" in text
    assert "second page" in text


def test_find_references_start_page_detects_boundary():
    pages = [
        "p1", "p2", "p3", "p4", "p5", "p6",
        "References\n[1] X. Y. A paper. 2020.",
        "[2] continued references",
        "[3] still references",
    ]
    assert find_references_start_page(pages) == 7  # 1-based


def test_find_references_start_page_none_when_not_isolable():
    # No standalone references heading on any page (e.g. two-column refs start
    # mid-page) → None, never a guess.
    assert find_references_start_page(["body", "more body", "ending text"]) is None


def test_find_references_start_page_empty_list():
    assert find_references_start_page([]) is None


@pytest.mark.asyncio
async def test_ingest_pdf_populates_layout_fields(monkeypatch):
    pages = [
        "An Interesting Paper Title\nAlice Smith\n"
        "Abstract\nWe propose a method. It works well.\n1. Introduction\nBody text.",
        "More body text in the middle.",
        "References\n[1] A. Author. A cited paper. 2020.",
    ]
    _fake_pages(monkeypatch, pages)

    async def fake_parse(refs_section, *, model, verbose=False):
        return "numeric", {}

    monkeypatch.setattr(ingest, "parse_references", fake_parse)

    paper = await ingest_pdf(Path("dummy.pdf"), model="ignored")
    assert paper.page_count == 3
    assert paper.references_start_page == 3
    # TeX-only structure fields stay at defaults on the PDF path.
    assert paper.author_block is None
    assert paper.section_titles == []


# ---------------------------------------------------------------------------
# PDFium normalization


def test_pdfium_line_endings_and_soft_hyphen_marks_are_normalized(monkeypatch):
    """PDFium emits CRLF and marks a joined line-break hyphen with U+FFFE
    ("evalu\\ufffeation"); both must vanish or sentences and refs won't match."""
    _fake_pages(monkeypatch, ["the evalu￾ation of\r\nagents"])
    assert page_texts(Path("dummy.pdf")) == ["the evaluation of\nagents"]


def test_real_pdf_extraction_keeps_word_spacing(tmp_path):
    """End to end through PDFium on a generated PDF: words must stay separate."""
    pdfium = pytest.importorskip("pypdfium2")
    raw = pdfium.raw
    doc = pdfium.PdfDocument.new()
    page = doc.new_page(612, 792)
    obj = raw.FPDFPageObj_NewTextObj(doc.raw, b"Helvetica", 10.0)
    text = "attacker activity is recorded"
    buf = (text + "\0").encode("utf-16-le")
    raw.FPDFText_SetText(obj, (raw.FPDF_WCHAR * (len(buf) // 2)).from_buffer_copy(buf))
    raw.FPDFPageObj_Transform(obj, 1, 0, 0, 1, 72, 700)
    raw.FPDFPage_InsertObject(page.raw, obj)
    raw.FPDFPage_GenerateContent(page.raw)
    out = tmp_path / "t.pdf"
    doc.save(str(out))
    assert "attacker activity is recorded" in page_texts(out)[0]


# ---------------------------------------------------------------------------
# author-year forms the strict pattern missed (found on a real AAAI paper)


def _ref(ref_id: str, author: str, year: int) -> Reference:
    return Reference(ref_id=ref_id, raw_text=ref_id, authors=[author], year=year)


def test_find_citations_matches_multiword_organizational_authors():
    refs = {
        "mitre": _ref("mitre", "The MITRE Corporation", 2026),
        "nist": _ref("nist", "National Institute of Standards and Technology", 2026),
    }
    body = (
        "Behavior is described in ATT&CK terms (The MITRE Corporation 2026). "
        "A privacy impact assessment covers handling (National Institute of Standards and Technology 2026)."
    )
    got = {c.ref_id for c in find_citations(body, refs, "author-year")}
    assert got == {"mitre", "nist"}


def test_find_citations_matches_three_author_lists():
    refs = {"slagell": _ref("slagell", "Slagell, A.", 2006)}
    body = "FLAIM offers several levels (Slagell, Lakkaraju, and Luo 2006)."
    assert [c.ref_id for c in find_citations(body, refs, "author-year")] == ["slagell"]


def test_find_citations_ignores_year_parentheticals_that_name_no_reference():
    refs = {"slagell": _ref("slagell", "Slagell, A.", 2006)}
    body = "The tool shipped in late 2006 (Version 3, 2006) and again (Slagell 2007)."
    assert find_citations(body, refs, "author-year") == []


def test_find_citations_refuses_an_ambiguous_name_match():
    refs = {"a": _ref("a", "Wang, L.", 2026), "b": _ref("b", "Wang, Y.", 2026)}
    body = "Two groups studied it (Wang, Li, and Chen 2026)."
    assert find_citations(body, refs, "author-year") == []


def test_et_al_does_not_end_the_cite_sentence():
    """'Coull et al. (2007) recovered ...' was cut after 'al.', so the cite site's
    sentence sent for verification was just 'Coull et al.'."""
    refs = {"coull": _ref("coull", "Coull, S. E.", 2007)}
    body = "Prior work. Coull et al. (2007) recovered real servers from anonymized traces. Next."
    (cite,) = find_citations(body, refs, "author-year")
    assert cite.sentence == "Coull et al. (2007) recovered real servers from anonymized traces."
