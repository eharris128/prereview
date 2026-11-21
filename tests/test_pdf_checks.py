"""Venue-independent PDF checks (run on every PDF, no --venue needed)."""

from __future__ import annotations

import pytest

from prereview.models import SubmissionFindingKind as K
from prereview.models import SubmissionSeverity as S
from prereview.pdf_checks import check_fonts_embedded, check_leftovers, check_working_title


@pytest.mark.parametrize("title", ["dfir-agents", "my_paper", "main", "Draft", "paper.v2"])
def test_working_title_flagged(title):
    (f,) = check_working_title(title)
    assert f.kind == K.WORKING_TITLE and f.severity == S.WARNING
    assert f.evidence == title


@pytest.mark.parametrize(
    "title",
    ["Anonymization as a Contract", "BERT", "GPT-4 Is All You Need", "Self-Attention", "", None],
)
def test_real_titles_not_flagged(title):
    assert check_working_title(title) == []


def test_leftovers_found_with_context():
    body = "As shown in Figure ?? the drop is small [?]. We will add this [TBD]. TODO: rerun."
    kinds = {f.detail.split(" in the PDF")[0] for f in check_leftovers(body)}
    assert kinds == {
        '1 undefined reference ("??")',
        '1 undefined citation ("[?]")',
        "2 draft markers",
    }


def test_leftovers_ignore_ordinary_question_marks():
    assert check_leftovers("Is this an incident?? Which accounts were used? (IR05)") == []


def test_unembedded_fonts_listed():
    (f,) = check_fonts_embedded({"CMR10": True, "Helvetica": False, "Arial": False})
    assert f.kind == K.UNEMBEDDED_FONT
    assert f.evidence == "Arial, Helvetica"
    assert check_fonts_embedded({"CMR10": True}) == []
