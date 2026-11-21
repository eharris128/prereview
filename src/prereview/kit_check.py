"""Compare a .tex submission against the venue's author kit (``--kit PATH``).

Nothing here is venue-specific: the facts come from the kit you downloaded, so the
check stays current for whatever kit you point it at instead of baking in one
year's version strings. Three checks:

1. Style files (``.sty`` / ``.cls`` / ``.bst``) next to the paper that differ from
   the kit's copies — an older kit's file, or a locally edited one. Reports the
   ``\\ProvidesPackage`` dates when there are any.
2. ``/TemplateVersion`` in the paper's ``\\pdfinfo`` differing from the kit's.
3. Packages and commands the kit's template marks as forbidden, in its comment
   convention ``% \\usepackage{float} -- This package is specifically forbidden``.
"""

from __future__ import annotations

import re
from pathlib import Path

from .models import SubmissionFinding, SubmissionFindingKind, SubmissionSeverity
from .texutils import strip_comments

_Kind = SubmissionFindingKind
_Sev = SubmissionSeverity

_STYLE_SUFFIXES = (".sty", ".cls", ".bst")
_PROVIDES_RE = re.compile(r"\\Provides(?:Package|Class|File)\s*\{[^}]*\}\s*\[([^\]]*)\]")
_TEMPLATE_VERSION_RE = re.compile(r"/TemplateVersion\s*\(([^)]*)\)")
_FORBIDDEN_LINE_RE = re.compile(r"^\s*%\s*(\\usepackage\{([^}]+)\}|\\[A-Za-z]+(?:\{-)?)\s+--\s+(.+?)\s*$", re.M)
_USEPACKAGE_RE = re.compile(r"\\(?:usepackage|RequirePackage)\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _provides(text: str) -> str | None:
    m = _PROVIDES_RE.search(text)
    return m.group(1).strip() if m else None


def _check_style_files(paper_dir: Path, kit_dir: Path) -> list[SubmissionFinding]:
    findings: list[SubmissionFinding] = []
    for kit_file in sorted(p for p in kit_dir.iterdir() if p.suffix in _STYLE_SUFFIXES):
        mine = paper_dir / kit_file.name
        if not mine.is_file() or mine.read_bytes() == kit_file.read_bytes():
            continue
        yours, theirs = _provides(_read(mine)), _provides(_read(kit_file))
        versions = f" (yours: {yours}; kit: {theirs})" if yours and theirs and yours != theirs else ""
        findings.append(
            SubmissionFinding(
                kind=_Kind.KIT_MISMATCH,
                severity=_Sev.WARNING,
                detail=(
                    f"{kit_file.name} differs from the author kit's copy{versions} — use the "
                    "kit's file unmodified"
                ),
            )
        )
    return findings


def _check_template_version(tex_text: str, kit_dir: Path) -> list[SubmissionFinding]:
    # First occurrence per template only: that is its preamble \pdfinfo. Later ones
    # are examples quoted in the instructions, and AuthorKit27 quotes the *other*
    # template's version there (CameraReady 2027.2 quotes 2027.1 and vice versa).
    kit_versions = {
        m.group(1).strip()
        for p in kit_dir.glob("*.tex")
        if (m := _TEMPLATE_VERSION_RE.search(strip_comments(_read(p))))
    }
    mine = _TEMPLATE_VERSION_RE.search(strip_comments(tex_text))
    if not kit_versions or mine is None or mine.group(1).strip() in kit_versions:
        return []
    return [
        SubmissionFinding(
            kind=_Kind.KIT_MISMATCH,
            severity=_Sev.WARNING,
            detail=(
                f"\\pdfinfo TemplateVersion is {mine.group(1).strip()} but the author kit's is "
                f"{', '.join(sorted(kit_versions))} — the paper may be built from an older template"
            ),
        )
    ]


def _forbidden(kit_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    """(package → reason, command literal → reason) from the kit's templates."""
    packages: dict[str, str] = {}
    commands: dict[str, str] = {}
    for p in sorted(kit_dir.glob("*.tex")):
        for m in _FORBIDDEN_LINE_RE.finditer(_read(p)):
            reason = m.group(3)
            if m.group(2):
                for name in m.group(2).split(","):
                    packages.setdefault(name.strip(), reason)
            else:
                commands.setdefault(m.group(1), reason)
    return packages, commands


def _check_forbidden(tex_text: str, kit_dir: Path) -> list[SubmissionFinding]:
    packages, commands = _forbidden(kit_dir)
    body = strip_comments(tex_text)
    findings: list[SubmissionFinding] = []
    used = {
        name.strip()
        for m in _USEPACKAGE_RE.finditer(body)
        for name in m.group(1).split(",")
    }
    for name in sorted(used & packages.keys()):
        findings.append(
            SubmissionFinding(
                kind=_Kind.FORBIDDEN_PACKAGE,
                severity=_Sev.BLOCKER,
                detail=f"\\usepackage{{{name}}}: the author kit says \"{packages[name]}\"",
            )
        )
    for literal, reason in sorted(commands.items()):
        pattern = re.escape(literal) + (r"(?![A-Za-z@])" if literal[-1].isalpha() else "")
        hits = len(re.findall(pattern, body))
        if hits:
            findings.append(
                SubmissionFinding(
                    kind=_Kind.FORBIDDEN_PACKAGE,
                    severity=_Sev.WARNING,
                    detail=(
                        f"{literal} used {hits} time{'s' if hits != 1 else ''}: the author kit "
                        f"says \"{reason}\""
                    ),
                )
            )
    return findings


def audit_against_kit(tex_path: Path, tex_text: str, kit_dir: Path) -> list[SubmissionFinding]:
    """All kit checks. ``kit_dir`` is the unpacked kit (the folder holding its
    ``.sty`` and template ``.tex`` files)."""
    return (
        _check_style_files(tex_path.parent, kit_dir)
        + _check_template_version(tex_text, kit_dir)
        + _check_forbidden(tex_text, kit_dir)
    )
