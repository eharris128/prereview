"""Agent SDK backend — run prereview's LLM calls through the Claude Code CLI.

Why a second backend exists: ``ANTHROPIC_API_KEY`` bills metered API credits, while
a Claude Code OAuth token (``CLAUDE_CODE_OAUTH_TOKEN``) draws on a Claude
subscription. The Agent SDK is the supported way to drive the latter
programmatically. It is a *harness*, not a transport — it spawns the local ``claude``
CLI as a subprocess and talks stream-json to it.

The shape we want here is a plain completion, not an agent. Left at its defaults the
SDK loads the user's ``~/.claude/CLAUDE.md``, project settings, and MCP servers into
every prompt — which, for a citation-verification call, means personal instructions
silently steering verdicts. Every option pinned in ``_build_options`` that looks
redundant is there to strip the harness back to "text in, text out"; see the comments
on each.

Deliberately dropped, because ``ClaudeAgentOptions`` has no equivalent: ``temperature``
and ``max_tokens``. Both are accepted and ignored on this path.
"""

from __future__ import annotations

import asyncio
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .llm import UsageLimitReached

_CLI_NAME = "claude"

MISSING_SDK_HINT = (
    "the Claude Agent SDK is not installed. Install the optional extra:\n"
    '    uv pip install -e ".[oauth]"'
)
MISSING_CLI_HINT = (
    f"no `{_CLI_NAME}` CLI was found: the Agent SDK's bundled copy is missing and "
    "none is on PATH. The SDK drives it as a subprocess, so Claude Code must be "
    "installed."
)

# A turn that blows the timeout is retried this many extra times before the call
# fails. The CLI already retries API errors itself (CLAUDE_CODE_MAX_RETRIES); this
# covers the case it cannot see: a turn that is still streaming when we give up.
_TIMEOUT_RETRIES = 1

# Usage-limit windows already warned about this process, so a long run warns once
# per window instead of once per call.
_RATE_LIMIT_WARNED: set[str] = set()



def sdk_importable() -> bool:
    """True if ``claude_agent_sdk`` can be imported."""
    try:
        import claude_agent_sdk  # noqa: F401
    except Exception:
        return False
    return True


def bundled_cli_path() -> Optional[Path]:
    """The CLI shipped inside the ``claude_agent_sdk`` wheel, if present."""
    try:
        import claude_agent_sdk
    except Exception:
        return None
    name = "claude.exe" if platform.system() == "Windows" else _CLI_NAME
    path = Path(claude_agent_sdk.__file__).parent / "_bundled" / name
    return path if path.is_file() else None


def cli_path() -> Optional[str]:
    """The CLI to spawn: ``claude`` on PATH first, else the SDK's bundled copy.

    PATH first because the bundled copy is frozen at whatever shipped with the
    pinned SDK, while an installed Claude Code keeps itself current: the bundled
    2.1.257 rejected Opus 5.5 outright ("version 2.1.280 or newer is required")
    where the installed 2.1.329 ran it. Passed to the SDK explicitly
    (``cli_path``), since left alone the SDK prefers its bundled copy.
    """
    on_path = shutil.which(_CLI_NAME)
    if on_path:
        return on_path
    bundled = bundled_cli_path()
    return str(bundled) if bundled is not None else None


def cli_available() -> bool:
    """True if the SDK has a ``claude`` CLI to shell out to."""
    return cli_path() is not None


def cli_logged_in(timeout_s: float = 20.0) -> bool:
    """True if the CLI reports a stored login (``claude auth status``).

    Lets ``--auth auto`` use an interactive ``claude login`` without a token in the
    environment. Any failure (no CLI, timeout, unparseable output) reads as False:
    this only decides a default, it never blocks an explicit choice.
    """
    cli = cli_path()
    if cli is None:
        return False
    try:
        out = subprocess.run(
            [cli, "auth", "status"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        ).stdout
        return bool(json.loads(out).get("loggedIn"))
    except Exception:
        return False


def agent_sdk_available() -> bool:
    """True only if *both* halves of the OAuth path are present.

    Used by ``--auth auto`` so a token present in the environment (``with-keys``
    injects one on every run) can't select a backend that would fail at the first
    model call.
    """
    return sdk_importable() and cli_available()


def unavailable_reason() -> Optional[str]:
    """The actionable half of the failure, or None when the path is usable."""
    if not sdk_importable():
        return MISSING_SDK_HINT
    if not cli_available():
        return MISSING_CLI_HINT
    return None


def resolve_model(model: str) -> str:
    """Map a litellm-style model name onto what the ``claude`` CLI expects.

    prereview's defaults carry litellm's provider prefix (``anthropic/claude-...``);
    the CLI wants a bare id or alias. Any other provider is a hard error rather than
    something to hand to the CLI and let it fail obscurely.
    """
    name = (model or "").strip()
    if not name:
        raise ValueError("empty model name")
    if "/" not in name:
        return name
    provider, _, rest = name.partition("/")
    if provider != "anthropic":
        raise ValueError(
            f"--auth oauth runs through Claude Code and only supports Anthropic "
            f"models; got {model!r}. Use --auth api-key for other providers."
        )
    if not rest:
        raise ValueError(f"model name has a provider prefix but no model: {model!r}")
    return rest


def _build_options(
    *,
    model: str,
    system: Optional[str],
    num_retries: int,
    timeout_s: float,
) -> Any:
    from claude_agent_sdk import ClaudeAgentOptions

    return ClaudeAgentOptions(
        cli_path=cli_path(),
        model=resolve_model(model),
        # A plain string replaces the system prompt outright (--system-prompt).
        # A {"type": "preset", "preset": "claude_code"} dict would prepend the whole
        # Claude Code agent prompt instead — never use it here.
        system_prompt=system or "",
        # The base tool set. An empty list emits `--tools ""`, which is what actually
        # leaves the model with no tools; allowed_tools below is only a permission
        # allowlist and would not disable anything on its own.
        tools=[],
        allowed_tools=[],
        # No CLAUDE.md, no settings.json, no MCP servers. This is the load-bearing
        # one: the default (["user", "project"]) would inject the operator's personal
        # instructions into every verification prompt.
        setting_sources=[],
        mcp_servers={},
        # mcp_servers={} only adds nothing; the CLI still connects the account's
        # claude.ai connectors on top. --strict-mcp-config is what keeps them out.
        strict_mcp_config=True,
        # If the model somehow emits a tool call anyway, deny it rather than block
        # forever waiting on an interactive prompt that nothing will answer.
        permission_mode="dontAsk",
        max_turns=1,
        # The CLI turns on extended thinking by default; the litellm path never does.
        # Left on, the bibliography parse spent ~9k hidden thinking tokens and took
        # 137s (vs 29s off) for identical output, blowing the 120s turn timeout.
        # The CLI maps this onto what each model accepts (Sonnet 5.5 and Opus 5.5
        # reject a raw {"type": "disabled"} at the API; through the CLI both ran).
        thinking={"type": "disabled"},
        # Each call would otherwise be saved as a session in the operator's Claude
        # Code history (one per citation verdict).
        extra_args={"no-session-persistence": None},
        env=_child_env(num_retries=num_retries, timeout_s=timeout_s),
    )


def _child_env(*, num_retries: int, timeout_s: float) -> dict[str, str]:
    """Environment overrides for the spawned CLI.

    ``ClaudeAgentOptions.env`` is merged *over* ``os.environ`` by the SDK, so
    everything in the parent environment is inherited — including
    ``ANTHROPIC_API_KEY``. Left alone, that key can shadow the OAuth token in the
    child and quietly bill the API instead of the subscription, which is exactly the
    failure this backend exists to avoid. The merge API offers no way to *remove* a
    variable, so blank it: the CLI is JavaScript and tests these with plain
    truthiness, where "" reads as unset.
    """
    return {
        "ANTHROPIC_API_KEY": "",
        "CLAUDE_CODE_MAX_RETRIES": str(num_retries),
        "API_TIMEOUT_MS": str(int(timeout_s * 1000)),
        # Without this every call also sends a Haiku request to title the session,
        # which spends subscription usage on nothing prereview reads.
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }


def _note_rate_limit(info: Any) -> None:
    """Warn once per window as a usage limit nears; stop cleanly once it is hit."""
    status = getattr(info, "status", None)
    window = getattr(info, "rate_limit_type", None) or "usage"
    resets_at = getattr(info, "resets_at", None)
    resets = (
        datetime.fromtimestamp(resets_at, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        if resets_at
        else "unknown"
    )
    if status == "rejected":
        raise UsageLimitReached(
            f"the Claude subscription's {window} usage limit has been reached "
            f"(resets {resets}). Re-run after the reset, or use --auth api-key."
        )
    if status == "allowed_warning" and window not in _RATE_LIMIT_WARNED:
        _RATE_LIMIT_WARNED.add(window)
        used = getattr(info, "utilization", None)
        pct = f"{used:.0%} used" if isinstance(used, (int, float)) else "nearing its limit"
        print(
            f"prereview: warning: Claude subscription {window} limit {pct} "
            f"(resets {resets}). A full review makes one call per citation plus the "
            "synthesis calls; --auth api-key bills the API instead.",
            file=sys.stderr,
            flush=True,
        )


async def agent_sdk_text(
    *,
    model: str,
    user: str,
    system: Optional[str] = None,
    num_retries: int,
    timeout_s: float,
    verbose: bool = False,
) -> str:
    """One prompt in, the assistant's text out.

    Raises on an unusable turn so the caller's boundary (verify/synthesize) can mark
    the run degraded, matching how the litellm path surfaces an exhausted retry.
    """
    reason = unavailable_reason()
    if reason is not None:
        raise RuntimeError(f"--auth oauth is unavailable: {reason}")

    from claude_agent_sdk import (
        AssistantMessage,
        RateLimitEvent,
        ResultMessage,
        TextBlock,
        query,
    )

    options = _build_options(
        model=model, system=system, num_retries=num_retries, timeout_s=timeout_s
    )

    if verbose:
        print(
            f"[llm] agent-sdk {options.model} call: {len(user)} chars in",
            file=sys.stderr,
            flush=True,
        )

    for attempt in range(_TIMEOUT_RETRIES + 1):
        chunks: list[str] = []
        result_text: Optional[str] = None
        terminal_reason: Optional[str] = None
        is_error = False
        api_error_status: Any = None
        try:
            # The SDK yields until the subprocess is done; a wedged CLI would otherwise
            # hang the whole pipeline, so bound the turn the way the litellm path
            # bounds a request.
            async with asyncio.timeout(timeout_s):
                async for message in query(prompt=user, options=options):
                    if isinstance(message, AssistantMessage):
                        for block in message.content:
                            if isinstance(block, TextBlock):
                                chunks.append(block.text)
                    elif isinstance(message, RateLimitEvent):
                        _note_rate_limit(message.rate_limit_info)
                    elif isinstance(message, ResultMessage):
                        terminal_reason = message.terminal_reason
                        result_text = message.result
                        is_error = bool(message.is_error)
                        api_error_status = message.api_error_status
            break
        except TimeoutError:
            if attempt < _TIMEOUT_RETRIES:
                if verbose:
                    print(
                        f"[llm] agent-sdk {options.model} turn exceeded {timeout_s:.0f}s; "
                        "retrying once",
                        file=sys.stderr,
                        flush=True,
                    )
                continue
            # asyncio's TimeoutError carries no message, which surfaced as a bare
            # "failed — TimeoutError: " with nothing to act on.
            raise TimeoutError(
                f"agent-sdk {options.model} call did not finish within "
                f"{timeout_s:.0f}s ({len(user)} chars in; "
                f"{_TIMEOUT_RETRIES + 1} attempts)"
            ) from None

    if is_error:
        raise RuntimeError(
            f"agent-sdk call failed (terminal_reason={terminal_reason!r}, "
            f"api_error_status={api_error_status!r})"
        )

    text = "".join(chunks).strip()
    if not text:
        # ResultMessage.result carries the final text when no assistant text block
        # was streamed; fall back to it before giving up.
        text = (result_text or "").strip()
    if not text:
        raise RuntimeError(
            f"agent-sdk call returned no text (terminal_reason={terminal_reason!r})"
        )

    if verbose:
        print(
            f"[llm] agent-sdk returned {len(text)} chars "
            f"(terminal_reason={terminal_reason!r})",
            file=sys.stderr,
            flush=True,
        )
    return text
