"""Tests for prereview.cli argument plumbing.

Only the deterministic, no-network parts: flag parsing and the early validation
errors that fire before the pipeline (and before the API-key check) runs.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from prereview import cli
from prereview.cli import _autoload_env, _DOTENV_KEYS, _build_parser, main


def test_parser_defaults_run_checklist_true():
    args = _build_parser().parse_args(["paper.tex"])
    assert args.run_checklist is True
    assert args.checklist is None


def test_parser_no_checklist_flag():
    args = _build_parser().parse_args(["paper.tex", "--no-checklist"])
    assert args.run_checklist is False


def test_parser_explicit_checklist_path():
    args = _build_parser().parse_args(["paper.tex", "--checklist", "c.tex"])
    assert args.run_checklist is True
    assert args.checklist == Path("c.tex")


def test_parser_defaults_run_anonymize_true():
    args = _build_parser().parse_args(["paper.tex"])
    assert args.run_anonymize is True
    assert args.authors is None


def test_parser_no_anonymize_flag():
    args = _build_parser().parse_args(["paper.tex", "--no-anonymize"])
    assert args.run_anonymize is False


def test_parser_authors_flag_parses():
    args = _build_parser().parse_args(["paper.tex", "--authors", "Smith,Jones"])
    assert args.authors == "Smith,Jones"


def test_main_threads_anonymize_args_to_pipeline(tmp_path: Path, monkeypatch):
    """--no-anonymize and --authors must reach run_pipeline."""
    from prereview import cli
    from prereview.models import CoverageReport

    captured = {}
    out = tmp_path / "p.review.md"

    async def fake_run(*a, **kw):
        captured.update(kw)
        out.write_text("# review\n")
        return out, CoverageReport()

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    tex = tmp_path / "p.tex"
    tex.write_text(r"\documentclass{article}")

    main([str(tex), "--no-anonymize", "--authors", "Smith"])
    assert captured["run_anonymize"] is False
    assert captured["authors"] == "Smith"


def test_parser_openreview_default_off():
    args = _build_parser().parse_args(["paper.tex"])
    assert args.run_openreview is False


def test_parser_openreview_flag_opts_in():
    args = _build_parser().parse_args(["paper.tex", "--openreview"])
    assert args.run_openreview is True


def test_openreview_creds_autoloaded_from_env(tmp_path: Path, monkeypatch):
    for k in ("OPENREVIEW_USERNAME", "OPENREVIEW_PASSWORD"):
        assert k in _DOTENV_KEYS
        monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("OPENREVIEW_USERNAME=u@x.com\nOPENREVIEW_PASSWORD=secret\n")
    inp = tmp_path / "paper.tex"
    inp.write_text("x")
    _autoload_env(inp)
    assert os.environ.get("OPENREVIEW_USERNAME") == "u@x.com"
    assert os.environ.get("OPENREVIEW_PASSWORD") == "secret"
    for k in ("OPENREVIEW_USERNAME", "OPENREVIEW_PASSWORD"):
        monkeypatch.delenv(k, raising=False)


def test_parser_artifacts_default_off():
    args = _build_parser().parse_args(["paper.tex"])
    assert args.run_artifacts is False


def test_parser_artifacts_flag_opts_in():
    args = _build_parser().parse_args(["paper.tex", "--artifacts"])
    assert args.run_artifacts is True


def test_hf_token_autoloaded_from_env(tmp_path: Path, monkeypatch):
    assert "HF_TOKEN" in _DOTENV_KEYS
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("HF_TOKEN=hf-secret\n")
    inp = tmp_path / "paper.tex"
    inp.write_text("x")
    _autoload_env(inp)
    assert os.environ.get("HF_TOKEN") == "hf-secret"
    monkeypatch.delenv("HF_TOKEN", raising=False)


def test_parser_numeric_default_on():
    args = _build_parser().parse_args(["paper.tex"])
    assert args.run_numeric is True


def test_parser_no_numeric_flag():
    args = _build_parser().parse_args(["paper.tex", "--no-numeric"])
    assert args.run_numeric is False


def test_parser_show_rating_default_off():
    args = _build_parser().parse_args(["paper.tex"])
    assert args.show_rating is False


def test_parser_show_rating_flag():
    args = _build_parser().parse_args(["paper.tex", "--show-rating"])
    assert args.show_rating is True


def test_parser_reviewer2_default_on():
    args = _build_parser().parse_args(["paper.tex"])
    assert args.run_reviewer2 is True


def test_parser_no_reviewer2_flag():
    args = _build_parser().parse_args(["paper.tex", "--no-reviewer2"])
    assert args.run_reviewer2 is False


def test_main_threads_reviewer2_flag_to_pipeline(tmp_path: Path, monkeypatch):
    from prereview import cli
    from prereview.models import CoverageReport

    captured = {}
    out = tmp_path / "p.review.md"

    async def fake_run(*a, **kw):
        captured.update(kw)
        out.write_text("# review\n")
        return out, CoverageReport()

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    tex = tmp_path / "p.tex"
    tex.write_text(r"\documentclass{article}")

    main([str(tex), "--no-reviewer2"])
    assert captured["run_reviewer2"] is False


def test_parser_venue_gate_baseline_defaults():
    args = _build_parser().parse_args(["paper.tex"])
    assert args.venue is None  # no venue by default; the table is opt-in per venue
    assert args.gate is False
    assert args.abstract_baseline is None


def test_parser_unknown_venue_errors(capsys):
    with pytest.raises(SystemExit) as exc:
        _build_parser().parse_args(["paper.tex", "--venue", "nope-99"])
    assert exc.value.code == 2  # argparse usage-error exit code
    assert "unknown venue 'nope-99'" in capsys.readouterr().err


def test_parser_accepts_configured_venue(monkeypatch):
    from prereview.venue_rules import VENUE_RULES

    monkeypatch.setitem(VENUE_RULES, "test-venue", _test_venue_rules())
    args = _build_parser().parse_args(["paper.tex", "--venue", "test-venue"])
    assert args.venue == "test-venue"


def _test_venue_rules():
    from prereview.venue_rules import VenueRules

    return VenueRules(
        venue_id="test-venue", page_limit_technical=9, references_excluded=True,
        requires_abstract=True, min_abstract_words=20, checklist_required=False,
        placeholder_markers=("todo",), color_table_macros=(),
    )


def test_parser_gate_and_baseline_parse():
    args = _build_parser().parse_args(["paper.tex", "--gate", "--abstract-baseline", "ab.txt"])
    assert args.gate is True
    assert args.abstract_baseline == Path("ab.txt")


def test_cli_gate_exit_4_on_hard_blocker(tmp_path: Path, monkeypatch, capsys):
    from prereview.models import CoverageReport

    tex = _stub_run_pipeline(
        monkeypatch, tmp_path,
        report=CoverageReport(gate_blockers=["residual author identity (Jane Smith)"]),
    )
    assert main([str(tex), "--gate"]) == 4
    assert "--gate failed" in capsys.readouterr().err


def test_cli_gate_clean_exits_0(tmp_path: Path, monkeypatch):
    from prereview.models import CoverageReport

    tex = _stub_run_pipeline(monkeypatch, tmp_path, report=CoverageReport(gate_blockers=[]))
    assert main([str(tex), "--gate"]) == 0


def test_cli_blockers_without_gate_do_not_change_exit(tmp_path: Path, monkeypatch):
    from prereview.models import CoverageReport

    tex = _stub_run_pipeline(
        monkeypatch, tmp_path, report=CoverageReport(gate_blockers=["something"])
    )
    # No --gate → advisory only → exit 0 despite blockers present.
    assert main([str(tex)]) == 0


def test_cli_gate_precedence_over_coverage_gap(tmp_path: Path, monkeypatch):
    """A hard blocker (4) outranks a coverage gap (3)."""
    from prereview.models import CoverageReport

    tex = _stub_run_pipeline(
        monkeypatch, tmp_path,
        report=CoverageReport(verification_degraded=1, gate_blockers=["blk"]),
    )
    assert main([str(tex), "--gate"]) == 4


def test_main_threads_venue_and_baseline_to_pipeline(tmp_path: Path, monkeypatch):
    from prereview import cli
    from prereview.models import CoverageReport

    captured = {}
    out = tmp_path / "p.review.md"

    async def fake_run(*a, **kw):
        captured.update(kw)
        out.write_text("# review\n")
        return out, CoverageReport()

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    tex = tmp_path / "p.tex"
    tex.write_text(r"\documentclass{article}")

    from prereview.venue_rules import VENUE_RULES

    monkeypatch.setitem(VENUE_RULES, "test-venue", _test_venue_rules())
    main([str(tex), "--venue", "test-venue", "--abstract-baseline", str(tmp_path / "ab.txt"), "--show-rating"])
    assert captured["venue"] == "test-venue"
    assert captured["abstract_baseline"] == (tmp_path / "ab.txt").resolve()
    assert captured["show_rating"] is True


def test_main_threads_no_venue_by_default(tmp_path: Path, monkeypatch):
    from prereview import cli
    from prereview.models import CoverageReport

    captured = {}
    out = tmp_path / "p.review.md"

    async def fake_run(*a, **kw):
        captured.update(kw)
        out.write_text("# review\n")
        return out, CoverageReport()

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    tex = tmp_path / "p.tex"
    tex.write_text(r"\documentclass{article}")

    main([str(tex)])
    assert captured["venue"] is None


def test_main_errors_on_missing_checklist(tmp_path: Path):
    tex = tmp_path / "paper.tex"
    tex.write_text(r"\documentclass{article}")
    with pytest.raises(SystemExit) as exc:
        main([str(tex), "--checklist", str(tmp_path / "does_not_exist.tex")])
    assert exc.value.code == 2  # argparse error exit code


def test_openalex_api_key_autoloaded_from_env(tmp_path: Path, monkeypatch):
    """OpenAlex now requires a key; OPENALEX_API_KEY placed in a .env next to the input
    must be loaded so the resolver can authenticate."""
    assert "OPENALEX_API_KEY" in _DOTENV_KEYS
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)  # so cwd/.env is the temp one, not the repo's real .env
    (tmp_path / ".env").write_text("OPENALEX_API_KEY=oa-secret\n")
    inp = tmp_path / "paper.tex"
    inp.write_text("x")
    _autoload_env(inp)
    assert os.environ.get("OPENALEX_API_KEY") == "oa-secret"
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)


# ---------------------------------------------------------------------------
# exit-code semantics + clean error surface (U8)


def _stub_run_pipeline(monkeypatch, tmp_path, *, report=None, raises=None):
    """Replace cli.run_pipeline so main() can be exercised without network/LLM."""
    from prereview import cli

    out = tmp_path / "p.review.md"

    async def fake_run(*a, **kw):
        if raises is not None:
            raise raises
        out.write_text("# review\n")
        return out, report

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    tex = tmp_path / "p.tex"
    tex.write_text(r"\documentclass{article}")
    return tex


def test_cli_exit_0_on_clean_coverage(tmp_path: Path, monkeypatch):
    from prereview.models import CoverageReport

    tex = _stub_run_pipeline(
        monkeypatch, tmp_path, report=CoverageReport(references_parsed=2, citations_checked=2, resolved=2)
    )
    assert main([str(tex)]) == 0


def test_cli_exit_3_on_coverage_gap(tmp_path: Path, monkeypatch, capsys):
    """A non-recoverable coverage gap exits 3 (scriptable) and explains itself; honest
    verdicts would still exit 0."""
    from prereview.models import CoverageReport

    tex = _stub_run_pipeline(
        monkeypatch, tmp_path, report=CoverageReport(citations_checked=1, verification_degraded=1)
    )
    assert main([str(tex)]) == 3
    assert "coverage gaps" in capsys.readouterr().err


def test_cli_exit_1_clean_message_no_traceback(tmp_path: Path, monkeypatch, capsys):
    """An unexpected pipeline error surfaces as a clean one-line message and exit 1 — no
    raw Python traceback."""
    tex = _stub_run_pipeline(monkeypatch, tmp_path, raises=RuntimeError("kaboom"))
    assert main([str(tex)]) == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "prereview: failed" in err and "kaboom" in err


# ---------------------------------------------------------------------------
# --auth credential selection
#
# `with-keys` injects ANTHROPIC_API_KEY *and* CLAUDE_CODE_OAUTH_TOKEN on every run,
# so which one wins — and whether a token without the [oauth] extra installed can
# select a backend that would die at the first model call — is the whole game here.


@pytest.fixture
def _auth_env(monkeypatch, tmp_path: Path):
    """A clean credential environment plus a stubbed pipeline.

    Returns a callable: run(*argv) -> the backend `main` settled on.
    """
    from prereview import cli, llm
    from prereview.models import CoverageReport

    original = llm.get_backend()
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)

    out = tmp_path / "p.review.md"

    async def fake_run(*a, **kw):
        out.write_text("# review\n")
        return out, CoverageReport()

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    tex = tmp_path / "p.tex"
    tex.write_text(r"\documentclass{article}")
    # A .env beside the input must not smuggle real credentials into the test.
    (tmp_path / ".env").write_text("")

    def run(*argv: str) -> str:
        main([str(tex), *argv])
        return llm.get_backend()

    yield run
    llm.set_backend(original)


def _sdk(monkeypatch, *, available: bool, logged_in: bool = False) -> None:
    from prereview import llm_agent_sdk

    monkeypatch.setattr(llm_agent_sdk, "sdk_importable", lambda: available)
    monkeypatch.setattr(llm_agent_sdk, "cli_available", lambda: available)
    monkeypatch.setattr(llm_agent_sdk, "cli_logged_in", lambda: logged_in)


def test_auth_defaults_to_auto():
    assert _build_parser().parse_args(["paper.tex"]).auth == "auto"


def test_auto_prefers_oauth_when_usable(monkeypatch, _auth_env):
    from prereview import llm

    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "t")
    _sdk(monkeypatch, available=True)
    assert _auth_env() == llm.BACKEND_AGENT_SDK


def test_auto_falls_back_to_api_key_when_sdk_missing(monkeypatch, _auth_env):
    """The reason auto checks availability and not just the env var: an install
    without the [oauth] extra would otherwise pick a backend that cannot run."""
    from prereview import llm

    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "t")
    _sdk(monkeypatch, available=False)
    assert _auth_env() == llm.BACKEND_LITELLM


def test_auto_errors_when_token_set_but_unusable_and_no_key(monkeypatch, _auth_env):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "t")
    _sdk(monkeypatch, available=False)
    with pytest.raises(SystemExit):
        _auth_env()


def test_auto_errors_with_no_credentials(monkeypatch, _auth_env):
    _sdk(monkeypatch, available=True)
    with pytest.raises(SystemExit):
        _auth_env()


def test_auto_uses_a_stored_login_when_nothing_else_is_set(monkeypatch, _auth_env, capsys):
    """With no key and no token, a `claude login` is the only working credential.
    auto uses it, but says so, since it spends subscription usage unprompted."""
    from prereview import llm

    _sdk(monkeypatch, available=True, logged_in=True)
    assert _auth_env() == llm.BACKEND_AGENT_SDK
    assert "claude login" in capsys.readouterr().err


def test_auto_prefers_an_api_key_over_a_stored_login(monkeypatch, _auth_env):
    """A key you set must beat a login you forgot about."""
    from prereview import llm

    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    _sdk(monkeypatch, available=True, logged_in=True)
    assert _auth_env() == llm.BACKEND_LITELLM


def test_auto_ignores_a_stored_login_when_sdk_missing(monkeypatch, _auth_env):
    _sdk(monkeypatch, available=False, logged_in=True)
    with pytest.raises(SystemExit):
        _auth_env()


def test_failure_message_names_the_stage_and_never_ends_blank(tmp_path: Path, monkeypatch, capsys):
    """A bare asyncio TimeoutError has no message; the run failed with
    'failed — TimeoutError: ' and nothing to act on."""
    from prereview import pipeline

    async def boom(*a, **kw):
        pipeline._enter_stage(False, f"Stage 1: ingesting (pdf mode) {tmp_path}/x.pdf")
        raise TimeoutError()

    monkeypatch.setattr(cli, "run_pipeline", boom)
    monkeypatch.setattr(cli, "_resolve_auth", lambda choice, parser: "litellm")
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    (tmp_path / ".env").write_text("")

    assert main([str(pdf)]) == 1
    err = capsys.readouterr().err
    assert "during Stage 1: ingesting (pdf mode)" in err
    assert str(tmp_path) not in err
    assert "TimeoutError: (no further detail)" in err


def test_explicit_api_key_ignores_an_available_oauth_token(monkeypatch, _auth_env):
    from prereview import llm

    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "t")
    _sdk(monkeypatch, available=True)
    assert _auth_env("--auth", "api-key") == llm.BACKEND_LITELLM


def test_explicit_oauth_ignores_an_api_key(monkeypatch, _auth_env):
    from prereview import llm

    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "t")
    _sdk(monkeypatch, available=True)
    assert _auth_env("--auth", "oauth") == llm.BACKEND_AGENT_SDK


def test_explicit_oauth_does_not_fall_back(monkeypatch, _auth_env, capsys):
    """Unlike auto, --auth oauth must fail loudly rather than quietly bill the API."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "t")
    _sdk(monkeypatch, available=False)
    with pytest.raises(SystemExit):
        _auth_env("--auth", "oauth")
    assert "[oauth]" in capsys.readouterr().err


def test_explicit_oauth_works_without_a_token_env_var(monkeypatch, _auth_env):
    """An interactive `claude login` is a working OAuth credential with no env var
    set, so --auth oauth must not demand one; the CLI is the authority on whether
    it can authenticate. (auto prefers explicit credentials -- see above.)"""
    from prereview import llm

    _sdk(monkeypatch, available=True)
    assert _auth_env("--auth", "oauth") == llm.BACKEND_AGENT_SDK


def test_explicit_api_key_without_key_errors(monkeypatch, _auth_env, capsys):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "t")
    _sdk(monkeypatch, available=True)
    with pytest.raises(SystemExit):
        _auth_env("--auth", "api-key")
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_oauth_token_autoloaded_from_env_file(tmp_path: Path, monkeypatch):
    assert "CLAUDE_CODE_OAUTH_TOKEN" in _DOTENV_KEYS
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("CLAUDE_CODE_OAUTH_TOKEN=oat-secret\n")
    _autoload_env(tmp_path / "p.tex")
    assert os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") == "oat-secret"
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)


def test_warns_up_front_when_s2_key_missing(tmp_path: Path, monkeypatch, capsys):
    from prereview.models import CoverageReport

    async def fake_run(*a, **kw):
        out = tmp_path / "p.review.md"
        out.write_text("# review\n")
        return out, CoverageReport()

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    monkeypatch.setattr(cli, "_resolve_auth", lambda choice, parser: "litellm")
    monkeypatch.delenv("S2_API_KEY", raising=False)
    pdf = tmp_path / "p.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    (tmp_path / ".env").write_text("")
    main([str(pdf)])
    assert "S2_API_KEY is not set" in capsys.readouterr().err

    monkeypatch.setenv("S2_API_KEY", "k")
    main([str(pdf)])
    assert "S2_API_KEY" not in capsys.readouterr().err


def test_kit_must_be_a_folder(tmp_path: Path, capsys):
    tex = tmp_path / "p.tex"
    tex.write_text(r"\documentclass{article}")
    with pytest.raises(SystemExit):
        main([str(tex), "--kit", str(tmp_path / "missing")])
    assert "unpacked author-kit folder" in capsys.readouterr().err


def test_kit_is_ignored_for_pdf_input_with_a_warning(tmp_path: Path, monkeypatch, capsys):
    from prereview.models import CoverageReport

    seen: dict = {}

    async def fake_run(*a, **kw):
        seen.update(kw)
        out = tmp_path / "p.review.md"
        out.write_text("# review\n")
        return out, CoverageReport()

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    monkeypatch.setattr(cli, "_resolve_auth", lambda choice, parser: "litellm")
    pdf = tmp_path / "p.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    (tmp_path / ".env").write_text("")
    kit = tmp_path / "kit"
    kit.mkdir()
    main([str(pdf), "--kit", str(kit)])
    assert seen["kit"] is None
    assert "--kit compares source files and needs .tex input" in capsys.readouterr().err
