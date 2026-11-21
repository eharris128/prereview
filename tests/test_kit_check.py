"""--kit: compare a .tex submission against an unpacked author kit."""

from __future__ import annotations

from pathlib import Path

from prereview.kit_check import audit_against_kit
from prereview.models import SubmissionFindingKind as K
from prereview.models import SubmissionSeverity as S

_TEMPLATE = r"""\documentclass{article}
\usepackage{venue}
\pdfinfo{
/TemplateVersion (2027.2)
}
% \usepackage{float} -- This package is specifically forbidden
% \usepackage{geometry} -- This package is specifically forbidden
% \clearpage -- No page breaks of any kind may be used
% \vspace{- -- No negative value may be used near a caption
\begin{document}
Instructions quote an older line: /TemplateVersion (2027.1)
\end{document}
"""


def _kit(tmp_path: Path) -> Path:
    kit = tmp_path / "kit"
    kit.mkdir()
    (kit / "Template.tex").write_text(_TEMPLATE)
    (kit / "venue.sty").write_text("\\ProvidesPackage{venue}[2027/10/21 Venue format]\n")
    return kit


def _paper(tmp_path: Path, tex: str, sty: str | None = None) -> Path:
    d = tmp_path / "paper"
    d.mkdir()
    (d / "main.tex").write_text(tex)
    if sty is not None:
        (d / "venue.sty").write_text(sty)
    return d / "main.tex"


def test_outdated_style_file_reports_both_versions(tmp_path):
    kit = _kit(tmp_path)
    tex = _paper(tmp_path, r"\usepackage{venue}", sty="\\ProvidesPackage{venue}[2027/05/04 Venue format]\n")
    (f,) = audit_against_kit(tex, tex.read_text(), kit)
    assert f.kind == K.KIT_MISMATCH and f.severity == S.WARNING
    assert "yours: 2027/05/04 Venue format; kit: 2027/10/21 Venue format" in f.detail


def test_identical_style_file_is_quiet(tmp_path):
    kit = _kit(tmp_path)
    tex = _paper(tmp_path, r"\usepackage{venue}", sty=(kit / "venue.sty").read_text())
    assert audit_against_kit(tex, tex.read_text(), kit) == []


def test_template_version_uses_the_preamble_not_quoted_examples(tmp_path):
    """The kit's instructions quote another version; only the preamble counts."""
    kit = _kit(tmp_path)
    old = _paper(tmp_path, "\\pdfinfo{\n/TemplateVersion (2027.1)\n}\n")
    (f,) = audit_against_kit(old, old.read_text(), kit)
    assert "TemplateVersion is 2027.1 but the author kit's is 2027.2" in f.detail


def test_forbidden_packages_block_and_commands_warn(tmp_path):
    kit = _kit(tmp_path)
    tex = _paper(
        tmp_path,
        "\\usepackage[margin=1in]{geometry}\n\\usepackage{xcolor,float}\n"
        "% \\usepackage{float} -- copied comment, not a use\n"
        "Text.\\clearpage More. \\vspace{-2pt} \\clearpagex\n",
    )
    findings = audit_against_kit(tex, tex.read_text(), kit)
    blockers = sorted(f.detail.split(":")[0] for f in findings if f.severity == S.BLOCKER)
    warnings = sorted(f.detail.split(" used")[0] for f in findings if f.severity == S.WARNING)
    assert blockers == ["\\usepackage{float}", "\\usepackage{geometry}"]
    assert warnings == ["\\clearpage", "\\vspace{-"]
