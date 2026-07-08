"""
Claude CLI dispatcher for the lab-notebook grader.

Replaces the Anthropic SDK call in handwriting_reader.py — the user runs
this hub on their Claude Code subscription, so an Anthropic API key is
not available. We shell out to ``claude -p`` with ``--json-schema`` to get
structured grading output without tool-use, and ``--add-dir`` so Claude
can Read the page images.

This is the only place that knows about the CLI; the rest of the grader
treats it as just another callable that returns the same dict shape the
GRADING_TOOL would have produced.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Default timeout per CLI call. Notebook grading with 5-10 pages takes
# 30-90s; 10 minutes is a generous safety ceiling.
DEFAULT_TIMEOUT_S = 600

# The model alias passed to ``claude --model``. ``sonnet`` always resolves
# to the latest Sonnet release, which is what we want for grading.
DEFAULT_MODEL = "sonnet"


def is_claude_cli_available() -> bool:
    """Return True iff the ``claude`` binary is on PATH."""
    return shutil.which("claude") is not None


def _resolve_claude_cmd() -> str:
    cmd = shutil.which("claude")
    if not cmd:
        raise RuntimeError(
            "claude CLI not found on PATH — install Claude Code or set "
            "ANTHROPIC_API_KEY to fall back to the SDK path."
        )
    return cmd


def grade_via_cli(
    pages: list,
    prompt: str,
    schema: dict[str, Any],
    model: str = DEFAULT_MODEL,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    progress_callback=None,
) -> dict[str, Any]:
    """Run ``claude -p`` with the page images and a JSON schema.

    Args:
        pages: list of objects with ``image_path`` (str) and optional
            ``enhanced_path`` attributes — i.e. ``PageInfo`` instances.
        prompt: the grading prompt body. Must NOT mention tool use; it
            should ask Claude to return JSON matching the schema.
        schema: JSON schema for the structured output. The CLI validates
            the response against it before returning, so a malformed
            response surfaces as an error rather than silent garbage.
        model: passed to ``--model`` (alias or full ID).
        timeout_s: subprocess timeout in seconds.
        progress_callback: optional ``callable(str)`` for status updates.

    Returns:
        The structured-output dict from ``--json-schema``. Same shape the
        GRADING_TOOL would have produced under tool-use.

    Raises:
        RuntimeError: CLI not on PATH, non-zero exit, or unparseable output.
        subprocess.TimeoutExpired: call exceeded ``timeout_s``.
    """
    cmd_path = _resolve_claude_cmd()

    # Resolve every image path and collect the unique parent directories
    # so we can pass them to ``--add-dir`` (the CLI sandboxes file access).
    image_paths: list[str] = []
    add_dirs: set[str] = set()
    for p in pages:
        raw = getattr(p, "enhanced_path", None) or getattr(p, "image_path", None)
        if not raw:
            continue
        path = Path(raw).resolve()
        if not path.exists():
            logger.warning("CLI grader: skipping missing page %s", path)
            continue
        image_paths.append(str(path))
        add_dirs.add(str(path.parent))

    if not image_paths:
        raise RuntimeError("grade_via_cli: no readable page images supplied")

    image_list = "\n".join(
        f"- Page {i + 1}: {path}" for i, path in enumerate(image_paths)
    )
    full_prompt = (
        "You are grading a student lab notebook. The pages of the "
        "submission are saved as image files at these paths:\n\n"
        f"{image_list}\n\n"
        "Use the Read tool to view each page image. Apply the rubric "
        "below, then return your grading decision as JSON matching the "
        "provided schema. Return ONLY the JSON — no surrounding text, no "
        "code fences.\n\n"
        f"{prompt}"
    )

    cmd = [
        cmd_path,
        "-p",
        "--model", model,
        "--output-format", "json",
        "--json-schema", json.dumps(schema),
        "--tools", "Read",
        "--permission-mode", "bypassPermissions",
    ]
    for d in sorted(add_dirs):
        cmd.extend(["--add-dir", d])
    cmd.append(full_prompt)

    if progress_callback:
        progress_callback(f"Invoking claude CLI ({len(image_paths)} pages)...")

    logger.info(
        "claude CLI grade: %d pages, model=%s, dirs=%s",
        len(image_paths), model, sorted(add_dirs),
    )

    # Inherit env but strip ANTHROPIC_API_KEY so the CLI uses OAuth — the
    # user explicitly does NOT want grading to consume the API key path.
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"claude CLI exited {result.returncode}: "
            f"{(result.stderr or result.stdout)[:1000]}"
        )

    return _parse_cli_output(result.stdout)


def grade_text_via_cli(
    image_paths: list[str],
    prompt: str,
    model: str = DEFAULT_MODEL,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    progress_callback=None,
) -> str:
    """Run ``claude -p`` over images and return the raw text response.

    Lower-level primitive for graders that already format their own JSON
    instructions (e.g. exam-grader). Unlike ``grade_via_cli`` this does
    not pass ``--json-schema`` — Claude's response is returned verbatim
    so the caller can parse it however it likes.

    Args:
        image_paths: absolute paths to page images.
        prompt: the full grading prompt. Must include any required
            output-format instructions; we do not wrap it.
        model: passed to ``--model`` (alias or full ID).
        timeout_s: subprocess timeout in seconds.
        progress_callback: optional ``callable(str)`` for status updates.

    Returns:
        The text returned in the ``result`` field of the CLI JSON wrapper.

    Raises:
        RuntimeError: CLI not on PATH, non-zero exit, or empty output.
        subprocess.TimeoutExpired: call exceeded ``timeout_s``.
    """
    cmd_path = _resolve_claude_cmd()

    resolved_paths: list[str] = []
    add_dirs: set[str] = set()
    for raw in image_paths:
        path = Path(raw).resolve()
        if not path.exists():
            logger.warning("CLI grader: skipping missing page %s", path)
            continue
        resolved_paths.append(str(path))
        add_dirs.add(str(path.parent))

    if not resolved_paths:
        raise RuntimeError("grade_text_via_cli: no readable page images supplied")

    image_list = "\n".join(
        f"- Page {i + 1}: {path}" for i, path in enumerate(resolved_paths)
    )
    full_prompt = (
        "The student submission pages are saved as image files at these "
        "paths:\n\n"
        f"{image_list}\n\n"
        "Use the Read tool to view each page image, then follow the "
        "grading instructions below.\n\n"
        f"{prompt}"
    )

    cmd = [
        cmd_path,
        "-p",
        "--model", model,
        "--output-format", "json",
        "--tools", "Read",
        "--permission-mode", "bypassPermissions",
    ]
    for d in sorted(add_dirs):
        cmd.extend(["--add-dir", d])
    cmd.append(full_prompt)

    if progress_callback:
        progress_callback(f"Invoking claude CLI ({len(resolved_paths)} pages)...")

    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}

    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout_s, env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"claude CLI exited {result.returncode}: "
            f"{(result.stderr or result.stdout)[:1000]}"
        )

    text = result.stdout.strip()
    if not text:
        raise RuntimeError("claude CLI produced empty stdout")
    try:
        wrapper = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"claude CLI returned non-JSON wrapper: {text[:500]}"
        ) from exc
    if isinstance(wrapper, dict) and wrapper.get("is_error"):
        raise RuntimeError(
            f"claude CLI reported error: {wrapper.get('result') or wrapper}"
        )
    raw_result = wrapper.get("result") if isinstance(wrapper, dict) else None
    if not isinstance(raw_result, str) or not raw_result.strip():
        raise RuntimeError(
            "claude CLI returned no text in 'result' field. "
            f"Wrapper keys: {list(wrapper.keys()) if isinstance(wrapper, dict) else type(wrapper)}"
        )
    return raw_result


def _parse_cli_output(stdout: str) -> dict[str, Any]:
    """Pull structured output from ``claude -p --output-format json``.

    Output shape (from a successful call with ``--json-schema``):
        {"type": "result", "subtype": "success",
         "result": "",
         "structured_output": {<your schema>},
         ...}

    Falls back to parsing ``result`` as raw JSON when ``structured_output``
    is missing — older CLI versions and some failure modes surface the
    payload there instead.
    """
    text = stdout.strip()
    if not text:
        raise RuntimeError("claude CLI produced empty stdout")

    try:
        wrapper = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"claude CLI returned non-JSON wrapper: {text[:500]}"
        ) from exc

    if isinstance(wrapper, dict) and wrapper.get("is_error"):
        raise RuntimeError(
            f"claude CLI reported error: {wrapper.get('result') or wrapper}"
        )

    payload = wrapper.get("structured_output") if isinstance(wrapper, dict) else None
    if isinstance(payload, dict):
        return payload

    # Older CLI versions (or when the schema validator was bypassed) put
    # the dict on the ``result`` field as a JSON-encoded string.
    raw_result = wrapper.get("result") if isinstance(wrapper, dict) else None
    if isinstance(raw_result, str) and raw_result.strip():
        try:
            parsed = json.loads(raw_result)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    raise RuntimeError(
        f"claude CLI succeeded but no structured_output present. "
        f"Wrapper keys: {list(wrapper.keys()) if isinstance(wrapper, dict) else type(wrapper)}"
    )
