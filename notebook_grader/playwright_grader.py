"""
Playwright-based grader — drives claude.ai through the user's logged-in
browser session. No API key, no CLI dependency.

Why this exists
---------------
The user runs this hub on their personal Claude subscription. The
``claude`` CLI is the cheapest path (uses OAuth, no API key) but still
counts against the CLI's usage budget. Driving claude.ai directly via a
persistent Playwright context uses the same session the user has open in
their normal browser — no separate auth, no CLI rate limit, fully
transparent.

Tradeoffs
---------
* Slower than the CLI (~30-60s per submission incl. browser launch).
* Brittle — claude.ai selectors change without notice. The selectors
  here are deliberately broad (semantic + fallback) so the most likely
  failure mode is a clear timeout, not silent mis-grading.
* First run requires manual login. The persistent context is at
  ``~/.professor-os/claude-browser-data`` — log into claude.ai once and
  the session is reused.

Public API
----------
``grade_via_playwright(pages, prompt, schema, ...) -> dict``
    Same input/output contract as ``claude_cli.grade_via_cli``. Returns
    the structured-output dict the GRADING_TOOL would have produced.

``is_playwright_grader_available() -> bool``
    True when Playwright is importable AND the browser data dir exists
    (i.e. the user has logged in at least once). False signals that the
    caller should fall back to the CLI.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Persistent context directory — separate from the Canvas browser data so
# Canvas-side dirty cookies don't break the Claude session and vice versa.
_BROWSER_DATA_DIR = os.path.join(
    os.path.expanduser("~"), ".professor-os", "claude-browser-data"
)

# Page identifiers / URLs
_CLAUDE_NEW_CHAT_URL = "https://claude.ai/new"
_CLAUDE_LOGIN_HINT_URL_FRAGMENTS = ("/login", "/oauth", "auth0.com")

# Defaults
_DEFAULT_TIMEOUT_MS = 180_000  # 3 minutes per page action
_RESPONSE_SETTLE_MS = 1500     # extra wait after stop-generating disappears
_RESPONSE_POLL_MS = 1000


def is_playwright_grader_available() -> bool:
    """Best-effort precondition check.

    Returns True when:
      * playwright is importable
      * the browser data dir exists (user has logged in at least once)
    Returns False otherwise — the caller should fall back to the CLI.
    """
    try:
        import playwright.sync_api  # noqa: F401
    except ImportError:
        return False
    return os.path.exists(_BROWSER_DATA_DIR)


def grade_via_playwright(
    pages: list,
    prompt: str,
    schema: dict[str, Any],
    timeout_ms: int = _DEFAULT_TIMEOUT_MS,
    progress_callback=None,
) -> dict[str, Any]:
    """Drive claude.ai with the page images and a JSON-output prompt.

    Args:
        pages: list of objects with ``image_path`` (str) and optional
            ``enhanced_path`` — i.e. ``PageInfo`` instances.
        prompt: the grading prompt body. The full message sent to Claude
            wraps this with explicit instructions to return ONLY a JSON
            code block matching ``schema``.
        schema: JSON schema for the structured response. Embedded into
            the prompt so Claude can target it.
        timeout_ms: per-action Playwright timeout.
        progress_callback: optional ``callable(str)``.

    Returns:
        Structured-output dict matching ``schema``.

    Raises:
        RuntimeError: Playwright unavailable, login required, or the
            response could not be parsed as JSON.
    """
    image_paths: list[str] = []
    for p in pages:
        raw = getattr(p, "enhanced_path", None) or getattr(p, "image_path", None)
        if not raw:
            continue
        path = Path(raw).resolve()
        if path.exists():
            image_paths.append(str(path))
    if not image_paths:
        raise RuntimeError("grade_via_playwright: no readable page images supplied")

    full_prompt = _build_browser_prompt(prompt, schema)
    response_text = _run_browser_grade(
        image_paths,
        full_prompt,
        timeout_ms=timeout_ms,
        progress_callback=progress_callback,
    )
    return _extract_json(response_text)


def grade_text_via_playwright(
    image_paths: list[str],
    prompt: str,
    timeout_ms: int = _DEFAULT_TIMEOUT_MS,
    progress_callback=None,
) -> str:
    """Drive claude.ai with image files + a self-contained prompt; return raw text.

    Lower-level primitive used by graders that already format their own
    JSON-output instructions (e.g. exam-grader) and don't need this module
    to wrap the prompt with a schema enforcer. Same browser session as
    ``grade_via_playwright`` — they share ``_BROWSER_DATA_DIR``.

    Args:
        image_paths: absolute paths to image files to upload.
        prompt: the full text to send. Must include any output-format
            instructions itself; this function does not wrap the prompt.
        timeout_ms: per-action Playwright timeout.
        progress_callback: optional ``callable(str)``.

    Returns:
        The raw assistant response text (no JSON parsing).
    """
    paths: list[str] = []
    for raw in image_paths:
        path = Path(raw).resolve()
        if path.exists():
            paths.append(str(path))
    if not paths:
        raise RuntimeError("grade_text_via_playwright: no readable page images supplied")

    return _run_browser_grade(
        paths,
        prompt,
        timeout_ms=timeout_ms,
        progress_callback=progress_callback,
    )


def _run_browser_grade(
    image_paths: list[str],
    full_prompt: str,
    *,
    timeout_ms: int,
    progress_callback,
) -> str:
    """Shared browser-driving core. Returns the raw assistant response text."""
    try:
        from playwright.sync_api import sync_playwright, TimeoutError as PWTimeout  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Playwright is not installed. `pip install playwright && playwright install chromium`"
        ) from exc

    os.makedirs(_BROWSER_DATA_DIR, exist_ok=True)

    if progress_callback:
        progress_callback(
            f"Launching browser to claude.ai ({len(image_paths)} pages)..."
        )

    with sync_playwright() as pw:
        ctx = pw.chromium.launch_persistent_context(
            _BROWSER_DATA_DIR,
            headless=False,  # claude.ai actively detects headless
            viewport={"width": 1280, "height": 900},
            channel="chrome",
        )
        try:
            page = ctx.pages[0] if ctx.pages else ctx.new_page()
            page.set_default_timeout(timeout_ms)

            page.goto(_CLAUDE_NEW_CHAT_URL, wait_until="domcontentloaded")

            # Bail loudly if the user isn't logged in — better than a
            # silent timeout deep inside selector waits.
            current_url = page.url
            if any(frag in current_url for frag in _CLAUDE_LOGIN_HINT_URL_FRAGMENTS):
                raise RuntimeError(
                    f"claude.ai redirected to login ({current_url}). "
                    f"Open the persistent context at {_BROWSER_DATA_DIR} "
                    "and log in once, then retry."
                )

            _wait_for_chat_ready(page)

            if progress_callback:
                progress_callback("Uploading page images...")

            _upload_files(page, image_paths)

            if progress_callback:
                progress_callback("Sending grading prompt...")

            _enter_prompt_and_send(page, full_prompt)

            if progress_callback:
                progress_callback("Waiting for Claude's response...")

            return _wait_for_response(page, timeout_ms)
        finally:
            try:
                ctx.close()
            except Exception:
                pass


# ─── Browser interaction helpers ─────────────────────────────────────────

def _wait_for_chat_ready(page) -> None:
    """Wait for the chat input editor to appear."""
    # ProseMirror is the editor library claude.ai uses; the contenteditable
    # div is the most stable anchor we have.
    editor = page.locator('div[contenteditable="true"]').first
    editor.wait_for(state="visible")


def _upload_files(page, image_paths: list[str]) -> None:
    """Attach the page images via the hidden file input."""
    # claude.ai exposes a hidden ``input[type="file"]`` that the +
    # button delegates to. ``set_input_files`` works on hidden inputs.
    file_inputs = page.locator('input[type="file"]')
    count = file_inputs.count()
    if count == 0:
        raise RuntimeError("claude.ai file input not found — selectors may have changed")
    file_inputs.first.set_input_files(image_paths)
    # Give the upload pipeline time to process
    page.wait_for_timeout(2000 + 500 * len(image_paths))


def _enter_prompt_and_send(page, prompt: str) -> None:
    """Type the prompt into the editor and submit."""
    editor = page.locator('div[contenteditable="true"]').first
    editor.click()
    # ``fill`` doesn't always work on contenteditable; type via keyboard
    # to ensure ProseMirror's input handlers fire correctly.
    page.keyboard.insert_text(prompt)
    page.wait_for_timeout(500)

    # Try the explicit Send button first (more robust against IME quirks
    # on Enter), fall back to keyboard.
    send_button = page.locator(
        'button[aria-label*="Send" i], button[data-testid*="send" i]'
    ).first
    if send_button.count() > 0 and send_button.is_enabled():
        send_button.click()
    else:
        page.keyboard.press("Enter")


def _wait_for_response(page, timeout_ms: int) -> str:
    """Wait for the response to finish streaming and return its text.

    Strategy: poll for the absence of a "Stop" / loading indicator. When
    Claude is still generating, claude.ai shows a stop-button. When it's
    finished, the button disappears or its label flips to "Send".
    """
    deadline = time.monotonic() + (timeout_ms / 1000.0)
    saw_loading = False
    while time.monotonic() < deadline:
        page.wait_for_timeout(_RESPONSE_POLL_MS)

        stop_btn = page.locator(
            'button[aria-label*="Stop" i], button[aria-label*="stop generating" i]'
        )
        is_streaming = stop_btn.count() > 0 and stop_btn.first.is_visible()

        if is_streaming:
            saw_loading = True
            continue
        if saw_loading:
            # Stop button has gone away — give the DOM a beat to settle
            # before scraping the assistant's last message.
            page.wait_for_timeout(_RESPONSE_SETTLE_MS)
            break
    else:
        raise RuntimeError(
            f"Timed out after {timeout_ms}ms waiting for claude.ai response"
        )

    return _extract_assistant_response(page)


def _extract_assistant_response(page) -> str:
    """Pull the text of the last assistant message off the page."""
    # Try a few selectors in priority order. claude.ai has changed these
    # historically; the broad ".prose" selector is the longest-lived.
    candidates = [
        '[data-testid*="assistant" i] .prose',
        '[data-testid*="message" i] .prose',
        'div.font-claude-message',
        'div[class*="assistant"] .prose',
        '.prose',
    ]
    for selector in candidates:
        nodes = page.locator(selector)
        if nodes.count() > 0:
            try:
                return nodes.last.inner_text()
            except Exception:
                continue
    raise RuntimeError(
        "Could not locate the assistant's response on claude.ai. "
        "DOM may have changed — update _extract_assistant_response selectors."
    )


# ─── Prompt + JSON parsing ───────────────────────────────────────────────

def _build_browser_prompt(prompt: str, schema: dict[str, Any]) -> str:
    """Wrap the grader prompt with explicit JSON-output instructions.

    Unlike the CLI (which has ``--json-schema``), the web UI offers no
    schema-validated output. We compensate by being very explicit: ONE
    JSON code fence, schema embedded, no commentary.
    """
    schema_text = json.dumps(schema, indent=2)
    return (
        "I am uploading the pages of a student lab notebook. Grade them "
        "according to the rubric below.\n\n"
        f"{prompt}\n\n"
        "=== OUTPUT FORMAT (STRICT) ===\n"
        "Respond with ONE fenced JSON code block and absolutely nothing "
        "else — no preamble, no explanation, no second block. The JSON "
        "must validate against this schema:\n\n"
        f"```json\n{schema_text}\n```\n\n"
        "Your response must be exactly:\n"
        "```json\n{ ... your grading decision ... }\n```\n"
    )


def _extract_json(response_text: str) -> dict[str, Any]:
    """Pull the JSON object out of Claude's response."""
    text = response_text.strip()

    # Prefer a fenced code block
    fence_match = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    if fence_match:
        candidate = fence_match.group(1)
    else:
        # Fall back to the first balanced { ... } chunk
        brace_match = re.search(r"\{[\s\S]*\}", text)
        if not brace_match:
            raise RuntimeError(
                f"No JSON object found in claude.ai response. "
                f"First 500 chars: {text[:500]}"
            )
        candidate = brace_match.group(0)

    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"claude.ai returned invalid JSON: {exc}. "
            f"Candidate (first 500 chars): {candidate[:500]}"
        ) from exc

    if not isinstance(data, dict):
        raise RuntimeError(
            f"claude.ai returned non-object JSON: {type(data).__name__}"
        )
    return data
