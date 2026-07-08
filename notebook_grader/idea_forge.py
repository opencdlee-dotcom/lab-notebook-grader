"""
Idea-forge fallback for the lab-notebook grader.

When the standard grading pass produces a suspicious result (score 0,
the BLANK fallback path fired, or every rubric item was deducted), this
module makes a *single* extra Claude API call that uses an idea-forge-
style prompt: lateral, generative, charitable.

The model is asked to brainstorm 3-5 alternative interpretations of the
submission ("what if pages are out of order?", "what if the analysis is
on a page that looked like calculations?"), commit to the most
plausible one, then re-grade against the same rubric using the same
``submit_grade`` tool.

Design notes
------------
- Reuses ``GRADING_TOOL``, ``_build_image_blocks`` and
  ``_build_grade_from_tool_input`` from :mod:`handwriting_reader` so the
  output schema is identical to the standard pass.
- One API call per brainstorm. No retries, no chains. Cost-conscious.
- Does NOT decide whether to keep the regrade — caller compares score
  deltas. Returns ``None`` on hard failure (no usable image blocks,
  empty response, or tool not invoked).
- Tags ``GradeResult.formatting_notes`` with
  ``idea_forge_brainstorm: regraded after standard pass`` so reviewers
  can tell at a glance.
"""

from __future__ import annotations

import logging
from typing import Optional

from .handwriting_reader import (
    GRADING_TOOL,
    _build_grade_from_tool_input,
    _build_image_blocks,
    build_grading_prompt_with_context,
)
from .models import CriteriaConfig, GradeResult, PageInfo

logger = logging.getLogger(__name__)


_IDEA_FORGE_MARKER = "idea_forge_brainstorm: regraded after standard pass"


# ---------------------------------------------------------------------------
# Trigger heuristic
# ---------------------------------------------------------------------------

def should_invoke_idea_forge(grade: GradeResult) -> bool:
    """Return ``True`` when the standard grading pass appears to have failed.

    Triggers (any one is sufficient):

    * ``score == 0`` — the BLANK fallback path almost certainly fired.
    * ``grade.is_blank`` — explicit BLANK deduction recorded.
    * 5 or more deductions — Claude probably dumped every rubric item.
    * ``deductions`` empty AND ``score < 10`` — paradoxical state, the
      standard pass returned a low score with no rationale.
    """
    if grade is None:
        return False
    if grade.score == 0:
        return True
    if grade.is_blank:
        return True
    if len(grade.deductions) >= 5:
        return True
    if not grade.deductions and grade.score < 10:
        return True
    return False


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _summarize_original_grade(grade: GradeResult) -> str:
    """Render a compact summary of the standard pass for the brainstorm prompt."""
    lines: list[str] = []
    lines.append(f"Score: {grade.score}/{grade.max_score}")
    if grade.is_blank:
        lines.append("Flagged as BLANK by the standard pass.")
    if grade.deductions:
        lines.append("Deductions taken:")
        for d in grade.deductions:
            lines.append(f"  - {d.category} (-{d.points}): {d.reason}")
    else:
        lines.append("Deductions taken: (none)")
    if grade.formatting_notes:
        lines.append(f"Formatting notes: {grade.formatting_notes}")
    return "\n".join(lines)


def _build_idea_forge_prompt(
    original_grade: GradeResult,
    criteria: CriteriaConfig,
) -> str:
    """Build the idea-forge brainstorming + regrading prompt.

    The prompt is structured in three explicit phases so the model can
    *think* before committing:

    1. **Brainstorm** — 3-5 alternative readings of the submission.
    2. **Commit**     — pick the single most plausible alternative.
    3. **Regrade**    — apply the same rubric under that interpretation
       and call ``submit_grade``.
    """
    summary = _summarize_original_grade(original_grade)
    rubric_block = build_grading_prompt_with_context(criteria, late=original_grade.late)

    return f"""You are doing a SECOND-PASS, charitable re-grade of a student lab notebook.
The standard grading pass already ran and produced a result that looks
suspicious — either zero score, a BLANK flag, every rubric item deducted,
or otherwise paradoxical. Your job is to think laterally before giving up.

=== Standard pass result ===
{summary}

=== Phase 1: Brainstorm (think out loud, do NOT call submit_grade yet) ===
List 3-5 *alternative interpretations* of what might actually be on these
pages that the standard pass could have missed. Be generative and
non-obvious. Examples of the angle to take:

  - What if the pages are out of order, or scanned upside-down, and the
    "blank" pages are actually content viewed from the wrong side?
  - What if the analysis section is written on a page that looked like
    raw calculations, or vice versa?
  - What if the student used a non-standard format (e.g. flow chart,
    bullet list, annotated diagram) that satisfies a rubric item even
    though it does not look like the canonical answer?
  - What if a graph is drawn freehand on a calculation page?
  - What if the whale sticker is partially hidden, faded, or on the
    BACK of the title page?
  - What evidence might be present but easy to miss because the standard
    pass pattern-matched on layout?

Charitably read every page. The student showed up; assume there is
*something* to grade unless the pages are genuinely blank.

=== Phase 2: Commit ===
Pick the single most plausible interpretation from your brainstorm. Name
it briefly.

=== Phase 3: Regrade ===
Under that interpretation, evaluate the submission against the rubric
below and call the submit_grade tool with your structured answer. Use
the SAME schema the standard pass uses — you are not adding new
categories, you are re-reading the evidence.

{rubric_block}

IMPORTANT:
- Only call submit_grade once, AFTER phases 1 and 2.
- If the charitable re-read still leaves the submission essentially
  blank or unreadable, return the BLANK deduction as before — but only
  after you have honestly tried each alternative interpretation.
- The positive_feedback field should reference whatever specific
  evidence your charitable read uncovered.
"""


# ---------------------------------------------------------------------------
# Tool extraction (mirrors handwriting_reader._extract_tool_input)
# ---------------------------------------------------------------------------

def _extract_tool_input(response) -> Optional[dict]:
    """Pull the ``submit_grade`` tool input out of a Claude response, if any."""
    for block in response.content:
        if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == "submit_grade":
            return block.input
    return None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def brainstorm_alternative_grade(
    api_key: str,
    pages: list[PageInfo],
    original_grade: GradeResult,
    criteria: CriteriaConfig,
    student_name: str = "",
    model: str = "claude-sonnet-5",
) -> GradeResult | None:
    """Run a single idea-forge brainstorm + regrade pass.

    Returns a NEW :class:`GradeResult` tagged with the idea-forge
    marker, or ``None`` if the brainstorm failed to produce a usable
    structured answer. The caller is responsible for comparing score
    deltas and deciding which result to keep.

    Two execution paths share the prompt:
      1. ``claude`` CLI (default): used when ``api_key`` is empty/None.
         The CLI's ``--json-schema`` validates the structured output, so
         we lose the chain-of-thought "brainstorm aloud first" pattern
         from tool_choice="auto" — the prompt instead asks Claude to
         brainstorm internally and emit the chosen interpretation as
         part of the formatting_notes field.
      2. Anthropic SDK (legacy fallback): when ``api_key`` is provided.
    """
    if not pages:
        logger.info("idea_forge: no pages provided, skipping brainstorm")
        return None

    prompt = _build_idea_forge_prompt(original_grade, criteria)

    # ── Dispatch when no API key: Playwright (preferred) → CLI ──────────
    if not api_key:
        tool_input: dict | None = None

        # Path 1: Playwright (preferred — no API key, no CLI quota)
        from .playwright_grader import (
            grade_via_playwright,
            is_playwright_grader_available,
        )

        if is_playwright_grader_available():
            try:
                tool_input = grade_via_playwright(
                    pages=pages,
                    prompt=prompt,
                    schema=GRADING_TOOL["input_schema"],
                )
            except Exception as exc:
                logger.warning(
                    "idea_forge: Playwright brainstorm failed (%s) — falling back to CLI",
                    exc,
                )
                tool_input = None

        # Path 2: Claude CLI fallback
        if tool_input is None:
            from .claude_cli import grade_via_cli, is_claude_cli_available

            if not is_claude_cli_available():
                logger.warning(
                    "idea_forge: no api_key, Playwright unavailable, and `claude` "
                    "CLI not on PATH — skipping brainstorm"
                )
                return None

            cli_model = "sonnet"
            if model and "haiku" in model.lower():
                cli_model = "haiku"
            elif model and "opus" in model.lower():
                cli_model = "opus"

            try:
                tool_input = grade_via_cli(
                    pages=pages,
                    prompt=prompt,
                    schema=GRADING_TOOL["input_schema"],
                    model=cli_model,
                )
            except Exception as exc:
                logger.warning("idea_forge: CLI brainstorm failed: %s", exc)
                return None

        new_grade = _build_grade_from_tool_input(
            tool_input,
            criteria,
            student_name or original_grade.student_name,
            original_grade.late,
        )
        new_grade.formatting_notes = (
            f"{_IDEA_FORGE_MARKER} | {new_grade.formatting_notes}"
            if new_grade.formatting_notes
            else _IDEA_FORGE_MARKER
        )
        return new_grade

    # ── Path 2: Anthropic SDK (when api_key explicitly provided) ─────────
    import anthropic

    image_blocks = _build_image_blocks(pages)
    if not image_blocks:
        logger.info("idea_forge: no usable image blocks after validation")
        return None

    client = anthropic.Anthropic(api_key=api_key)

    try:
        response = client.messages.create(
            model=model,
            # Slightly larger budget than the standard pass — the model
            # is also writing brainstorm text before tool-calling.
            max_tokens=6144,
            # Thinking explicitly off: Sonnet 5 defaults to adaptive
            # thinking when omitted; the brainstorm-aloud pattern below
            # already provides the deliberation this pass needs.
            thinking={"type": "disabled"},
            tools=[GRADING_TOOL],
            # tool_choice="auto" lets the model think in plain text
            # during phases 1-2 and only call the tool in phase 3.
            tool_choice={"type": "auto"},
            messages=[
                {
                    "role": "user",
                    "content": [
                        *image_blocks,
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
    except anthropic.APIError as exc:
        logger.warning("idea_forge: API error during brainstorm: %s", exc)
        return None

    tool_input = _extract_tool_input(response)
    if tool_input is None:
        logger.info("idea_forge: model did not call submit_grade; skipping")
        return None

    new_grade = _build_grade_from_tool_input(
        tool_input,
        criteria,
        student_name or original_grade.student_name,
        original_grade.late,
    )

    # Tag formatting_notes so reviewers can see this came from the fallback.
    if new_grade.formatting_notes:
        new_grade.formatting_notes = (
            f"{_IDEA_FORGE_MARKER} | {new_grade.formatting_notes}"
        )
    else:
        new_grade.formatting_notes = _IDEA_FORGE_MARKER

    return new_grade
