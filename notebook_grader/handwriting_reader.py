"""
Claude API-powered handwriting reader and grading engine.
Sends page images to Claude Vision for transcription and rubric evaluation.

Uses Claude's tool-use (structured output) to get reliable JSON responses
instead of brittle free-text parsing.
"""

import base64
import io
import json
import logging
import os
from pathlib import Path
from typing import Optional

from .models import (
    CriteriaConfig,
    Deduction,
    GradeResult,
    PageInfo,
    StudentSubmission,
)
from .rubric import (
    COMMENT_BANK,
    RUBRIC_CATEGORIES,
    assemble_comment,
    compute_grade,
    is_criterion_active,
)
from .lessons import build_lessons_prompt

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Claude Vision API image limits
# ---------------------------------------------------------------------------
MAX_IMAGE_LONG_SIDE = 1568          # px — Claude's recommended max
MAX_IMAGE_FILE_BYTES = 18_000_000   # 18 MB — safety margin below 20 MB API limit
RETRY_MAX_LONG_SIDE = 1024          # px — for retry after API rejection
RETRY_JPEG_QUALITY = 70             # JPEG quality for retry compression
_DEFAULT_JPEG_QUALITY = 85


# ---------------------------------------------------------------------------
# Structured output tool definition for Claude
# ---------------------------------------------------------------------------

GRADING_TOOL = {
    "name": "submit_grade",
    "description": "Submit the grading result for a student lab notebook.",
    "input_schema": {
        "type": "object",
        "properties": {
            "whale_sticker_found": {
                "type": "boolean",
                "description": "Whether the whale sticker/stamp was found on any page.",
            },
            "whale_sticker_page": {
                "type": ["integer", "null"],
                "description": "Page number where whale sticker was found, or null if not found.",
            },
            "deductions": {
                "type": "array",
                "description": "List of rubric deductions to apply.",
                "items": {
                    "type": "object",
                    "properties": {
                        "category": {
                            "type": "string",
                            "enum": [
                                "whale_sticker", "toc", "lab_title_date", "purpose",
                                "on_time", "complete_doc", "materials_methods",
                                "results", "graph_trendline", "graph_axes",
                                "graph_units", "calc_steps", "calc_equations",
                                "calc_correct", "calc_values", "analysis",
                            ],
                            "description": "Rubric category for this deduction.",
                        },
                        "points": {
                            "type": "number",
                            "minimum": 0,
                            "description": "Points to deduct (positive number, e.g. 5 means -5).",
                        },
                        "reason": {
                            "type": "string",
                            "description": "Brief explanation of why this deduction applies.",
                        },
                        "comment_key": {
                            "type": "string",
                            "enum": [
                                "WHALE_STAMP", "TOC", "PURPOSE", "PURPOSE_FULL",
                                "LATE", "NO_MM", "NO_RESULTS", "NO_GRAPH",
                                "NO_AXES", "NO_UNITS", "CALC_NO_STEPS",
                                "CALC_NO_EQ", "CALC_ERRORS", "CALC_MISSING",
                                "NO_ANALYSIS", "SHORT_ANALYSIS", "THIN_ANALYSIS",
                                "FORMAT_WARNING", "BLANK", "RESUBMIT",
                            ],
                            "description": "Comment bank key for this deduction.",
                        },
                    },
                    "required": ["category", "points", "reason", "comment_key"],
                },
            },
            "opener_element": {
                "type": "string",
                "enum": ["table", "graph", "diagram", "data", "notes"],
                "description": "The strongest element in the submission to compliment in the opener.",
            },
            "positive_feedback": {
                "type": "string",
                "description": (
                    "A specific, genuine compliment about something the student did well. "
                    "Reference a concrete detail from their notebook."
                ),
            },
            "formatting_notes": {
                "type": "string",
                "description": "Notes about scan quality, orientation issues, or pages that need TA review. Empty string if no issues.",
            },
            "transcription_notes": {
                "type": "string",
                "description": "Notes about sections that were hard to read. Empty string if all clear.",
            },
        },
        "required": [
            "whale_sticker_found", "whale_sticker_page", "deductions",
            "opener_element", "positive_feedback", "formatting_notes",
            "transcription_notes",
        ],
    },
}


def encode_image(image_path: str) -> tuple[str, str]:
    """Read an image file and return (base64_data, media_type)."""
    suffix = Path(image_path).suffix.lower()
    media_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    media_type = media_types.get(suffix, "image/jpeg")

    with open(image_path, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("utf-8")

    return data, media_type


def validate_and_prepare_image(
    image_path: str,
    max_long_side: int = MAX_IMAGE_LONG_SIDE,
    max_file_bytes: int = MAX_IMAGE_FILE_BYTES,
    jpeg_quality: int = _DEFAULT_JPEG_QUALITY,
) -> tuple[str, str] | None:
    """Validate, resize if needed, and base64-encode an image for the Claude API.

    Returns (base64_data, media_type) or None if the image is unusable.
    """
    from PIL import Image

    if not os.path.exists(image_path) or os.path.getsize(image_path) == 0:
        logger.warning("Skipping missing/empty image: %s", image_path)
        return None

    try:
        img = Image.open(image_path)
        img.load()  # force full decode to catch corruption
    except Exception:
        logger.warning("Skipping corrupted image: %s", image_path)
        return None

    # Convert RGBA/palette to RGB for JPEG compatibility
    if img.mode in ("RGBA", "P", "LA"):
        img = img.convert("RGB")
    elif img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    # Resize if dimensions exceed limit
    w, h = img.size
    long_side = max(w, h)
    if long_side > max_long_side:
        ratio = max_long_side / long_side
        new_size = (int(w * ratio), int(h * ratio))
        img = img.resize(new_size, Image.LANCZOS)
        logger.info("Resized %s from %dx%d to %dx%d", image_path, w, h, *new_size)

    # Encode to JPEG in memory, reducing quality if still too large
    for quality in (jpeg_quality, 70, 50):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, subsampling=0)
        raw_bytes = buf.getvalue()
        if len(raw_bytes) <= max_file_bytes:
            break
        logger.info("Image %s still %d bytes at quality %d, reducing...",
                     image_path, len(raw_bytes), quality)
    else:
        logger.warning("Skipping image too large even at quality 50: %s (%d bytes)",
                        image_path, len(raw_bytes))
        img.close()
        return None

    img.close()
    data = base64.standard_b64encode(raw_bytes).decode("utf-8")
    return data, "image/jpeg"


def _build_image_blocks(
    pages: list[PageInfo],
    max_long_side: int = MAX_IMAGE_LONG_SIDE,
    jpeg_quality: int = _DEFAULT_JPEG_QUALITY,
    progress_callback=None,
) -> list[dict]:
    """Build API content blocks from page images with validation."""
    image_blocks = []
    for page in pages:
        img_path = page.enhanced_path or page.image_path
        result = validate_and_prepare_image(
            img_path, max_long_side=max_long_side, jpeg_quality=jpeg_quality,
        )
        if result is None:
            if progress_callback:
                progress_callback(f"Skipping page {page.page_number}: image could not be processed")
            continue
        data, media_type = result
        image_blocks.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": data,
            },
        })
        image_blocks.append({
            "type": "text",
            "text": f"[Page {page.page_number}]",
        })
    return image_blocks


def build_survey_prompt(pages: list[PageInfo], criteria: CriteriaConfig) -> str:
    """Build the prompt for the initial page survey pass."""
    criteria_text = []
    if criteria.whale_stamp:
        criteria_text.append("- Check the TOP margin/upper corner of each page for a whale stamp/sticker. Stop as soon as you find it.")
        criteria_text.append("- Treat a real whale stamp, whale sticker, or a clear whale drawing/photo used as stamp evidence as satisfying this criterion.")
        criteria_text.append("- If you do NOT see whale evidence on the first pass, do a second slower pass over the top of EVERY page before reporting it missing.")
        criteria_text.append("- Only report the whale stamp/sticker as missing if BOTH passes found nothing.")
        criteria_text.append("- If found, report the page number where you found the first acceptable whale evidence.")
    criteria_text.append("- Identify each page's content type: title page, written text, table, graph, calculations, blank")
    criteria_text.append("- Identify which rubric section each page belongs to")
    criteria_text.append("- Note page orientation (right-side up, sideways, upside down)")

    return f"""You are grading a student lab notebook. Survey ALL pages and report:

{chr(10).join(criteria_text)}

Section identification guide:
| Section | Look for |
|---------|----------|
| Title / Pre-lab | Lab number, title, date, whale sticker, purpose statement |
| Materials & Methods | Procedural steps, equipment lists |
| Results | Data tables, graphs, raw measurements |
| Calculations | Math work, formulas, step-by-step numbers |
| Analysis / Conclusion | Explanation paragraphs, references to data, error analysis |

After surveying all pages, use the submit_grade tool to submit your grading results."""


def build_grading_prompt(criteria: CriteriaConfig, late: bool = False) -> str:
    """Build the rubric evaluation prompt for tool-use grading."""
    return build_grading_prompt_with_context(criteria, late=late)


def build_grading_prompt_with_context(
    criteria: CriteriaConfig,
    late: bool = False,
    profile_prompt_addendum: str = "",
) -> str:
    """Build the rubric evaluation prompt for tool-use grading."""
    sections = []
    sections.append("Grade this student lab notebook. Start at 30 points and subtract deductions.")
    sections.append("Use the submit_grade tool to return your results.\n")

    sections.append("RUBRIC \u2014 only deduct for criteria listed below:")

    if criteria.whale_stamp:
        sections.append("- whale_sticker: -5 if whale stamp/sticker is missing on ALL pages (check top of each page)")
        sections.append("  Acceptable evidence includes a real whale stamp, whale sticker, or a clear whale drawing/photo used as stamp evidence.")
        sections.append("  Before taking this deduction, do two deliberate passes over the top of every page and double-confirm the stamp/sticker is not present.")
        sections.append("  If you found whale evidence, do not deduct and record the page where it appears.")

    sections.append("- toc: -1 if table of contents is missing")
    sections.append("- lab_title_date: -5 if lab number, title, or date is missing")
    sections.append("- purpose: -5 if no clear purpose of experiment (use PURPOSE_FULL comment key)")
    sections.append("- materials_methods: -5 if missing or incomplete")
    sections.append("- results: -5 if no results section")

    if criteria.graph_trendline_r2:
        sections.append("- graph_trendline: -5 if graph with trendline/R\u00b2 is missing")
    if criteria.graph_axes_labels:
        sections.append("- graph_axes: -1 if graph axes are not labeled")
    if criteria.graph_units_on_axes:
        sections.append("- graph_units: -1 if units are missing on graph axes")
    if criteria.calculations:
        sections.append("- calc_steps: -2.5 if step-by-step work is not shown")
        sections.append("- calc_equations: -2.5 if equations not written out before plugging in numbers")
        sections.append("- calc_correct: -2 for math errors (follow the mistake through, deduct once)")
        sections.append("- calc_values: -2 if required values are missing")

    sections.append("- analysis: -7 if completely missing, -3 if less than half a page (use SHORT_ANALYSIS)")
    sections.append("  For thin-but-present analysis, use THIN_ANALYSIS (no point deduction, just feedback)")

    if late:
        sections.append("\nNOTE: This submission was marked LATE. Include an on_time deduction of 5 points with comment key LATE.")

    sections.append("\nIMPORTANT:")
    sections.append("- Only include deductions that actually apply. An empty deductions array means 30/30.")
    sections.append("- For positive_feedback, reference something SPECIFIC from their actual work.")
    sections.append("- If a page is blank or nearly blank, use BLANK or RESUBMIT comment key with complete_doc category.")
    if criteria.whale_stamp:
        sections.append("- Whale stamp misses are a known failure mode.")
        sections.append("- Do not take a whale_sticker deduction after a single scan.")
        sections.append("- A whale_sticker deduction is allowed only after two full passes over the tops of all pages found no acceptable whale evidence.")
        sections.append("- When whale evidence is present, prefer a false positive over a false negative only if the whale image is clearly visible; otherwise keep checking.")

    # Inject lessons from past TA corrections
    lessons_text = build_lessons_prompt()
    if lessons_text:
        sections.append(lessons_text)

    if profile_prompt_addendum:
        sections.append("\n" + profile_prompt_addendum.strip())

    return "\n".join(sections)


def grade_submission_with_claude(
    api_key: str,
    pages: list[PageInfo],
    criteria: CriteriaConfig,
    student_name: str = "",
    late: bool = False,
    profile_prompt_addendum: str = "",
    model: str = "claude-sonnet-5",
    progress_callback=None,
) -> GradeResult:
    """
    Send page images to Claude for survey + grading via tool use.

    Uses structured output (tool_choice="any") so Claude returns a typed
    JSON schema instead of free text. This eliminates parsing failures.

    When ``api_key`` is empty, dispatches to Playwright (preferred — uses
    the user's logged-in claude.ai session, no key, no CLI quota) and
    falls back to the ``claude`` CLI. Construction of the Anthropic
    client is deferred until we actually need the SDK so the SDK's
    "api_key required" check doesn't fire on the no-key path.
    """
    blank_result = GradeResult(
        student_name=student_name,
        score=0,
        deductions=[Deduction("complete_doc", 30, "No readable pages", "BLANK")],
        comment=COMMENT_BANK["BLANK"],
    )

    # Build image content blocks first — the readability filter applies
    # to every dispatch path (SDK / Playwright / CLI). If nothing
    # survives, return early without touching any backend.
    image_blocks = _build_image_blocks(pages, progress_callback=progress_callback)
    if not image_blocks:
        return blank_result

    if progress_callback:
        progress_callback("Sending pages to Claude for grading...")

    # Combined survey + grading prompt — shared across all dispatch paths.
    prompt = (
        build_survey_prompt(pages, criteria)
        + "\n\n---\n\n"
        + build_grading_prompt_with_context(
            criteria,
            late=late,
            profile_prompt_addendum=profile_prompt_addendum,
        )
    )

    # ── No-key dispatch: Playwright → CLI ─────────────────────────────
    # Hub passes api_key="" when the user has a logged-in claude.ai
    # session or `claude` CLI on PATH; both bypass the SDK entirely.
    if not api_key:
        tool_input: Optional[dict] = None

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
                    "Playwright grading failed (%s) — falling back to CLI",
                    exc,
                )
                tool_input = None

        if tool_input is None:
            from .claude_cli import grade_via_cli, is_claude_cli_available

            if not is_claude_cli_available():
                raise RuntimeError(
                    "No api_key, Playwright unavailable, and `claude` CLI "
                    "not on PATH — no grading backend reachable."
                )
            cli_model = "sonnet"
            if model and "haiku" in model.lower():
                cli_model = "haiku"
            elif model and "opus" in model.lower():
                cli_model = "opus"
            tool_input = grade_via_cli(
                pages=pages,
                prompt=prompt,
                schema=GRADING_TOOL["input_schema"],
                model=cli_model,
            )

        if tool_input is None:
            return blank_result
        return _build_grade_from_tool_input(
            tool_input, criteria, student_name, late
        )

    # ── SDK path (api_key provided) ───────────────────────────────────
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)

    # Send to API with retry on image processing errors.
    #
    # Prompt caching: the rubric prompt + GRADING_TOOL schema are identical
    # across every student in a batch (a function of CriteriaConfig + late).
    # Marking them with cache_control lets Anthropic cache that prefix on
    # the first call and re-use it on calls 2..N at ~10% input-token cost.
    # The student-varying images stay in the user message, so they aren't
    # cached. The system block + tools form the cacheable prefix.
    cached_tool = {**GRADING_TOOL, "cache_control": {"type": "ephemeral"}}
    cached_system = [
        {"type": "text", "text": prompt, "cache_control": {"type": "ephemeral"}}
    ]

    max_retries = 2
    response = None
    for attempt in range(max_retries + 1):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=4096,
                # Thinking explicitly off: Sonnet 5 defaults to adaptive
                # thinking when the field is omitted, which would change
                # grading behavior and eat the 4096-token budget.
                thinking={"type": "disabled"},
                system=cached_system,
                tools=[cached_tool],
                tool_choice={"type": "any"},
                messages=[
                    {
                        "role": "user",
                        "content": image_blocks,
                    }
                ],
            )
            break
        except anthropic.BadRequestError as e:
            if "Could not process image" in str(e) and attempt < max_retries:
                logger.warning("API rejected images (attempt %d), retrying with smaller images...", attempt + 1)
                if progress_callback:
                    progress_callback(f"Image rejected by API, retrying with smaller images (attempt {attempt + 2})...")
                image_blocks = _build_image_blocks(
                    pages,
                    max_long_side=RETRY_MAX_LONG_SIDE,
                    jpeg_quality=RETRY_JPEG_QUALITY,
                    progress_callback=progress_callback,
                )
                if not image_blocks:
                    return blank_result
                continue
            raise
        except anthropic.APIError as e:
            if attempt < max_retries:
                logger.warning("API error (attempt %d): %s", attempt + 1, e)
                if progress_callback:
                    progress_callback(f"API error, retrying (attempt {attempt + 2})...")
                continue
            raise

    if response is None:
        return blank_result

    # Cache-hit telemetry. response.usage exposes cache_creation_input_tokens
    # (tokens written to the cache on this call) and cache_read_input_tokens
    # (tokens served from a cached prefix). On call 1 of a batch we expect
    # creation > 0, read = 0; on calls 2..N within the 5-min TTL we expect
    # creation = 0, read > 0 (~ the rubric+tool size). Logged at INFO so a
    # caller running with -v can sanity-check that the perf wins are real
    # without parsing the API response themselves.
    usage = getattr(response, "usage", None)
    if usage is not None:
        cache_create = getattr(usage, "cache_creation_input_tokens", 0) or 0
        cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
        input_tokens = getattr(usage, "input_tokens", 0) or 0
        output_tokens = getattr(usage, "output_tokens", 0) or 0
        logger.info(
            "[%s] tokens: in=%d out=%d cache_write=%d cache_read=%d",
            student_name or "(unnamed)",
            input_tokens, output_tokens, cache_create, cache_read,
        )

    if progress_callback:
        progress_callback("Parsing Claude's response...")

    # Extract the tool call result
    tool_input = _extract_tool_input(response)
    if tool_input is None:
        # Fallback: try legacy text parsing if tool use somehow failed
        for block in response.content:
            if hasattr(block, "text"):
                return _parse_legacy_response(block.text, criteria, student_name, late)
        # Total failure
        return GradeResult(
            student_name=student_name,
            score=0,
            deductions=[Deduction("complete_doc", 30, "Failed to parse response", "BLANK")],
            comment="Grading response could not be parsed. Please retry.",
        )

    return _build_grade_from_tool_input(tool_input, criteria, student_name, late)


def _extract_tool_input(response) -> Optional[dict]:
    """Extract the submit_grade tool input from Claude's response."""
    for block in response.content:
        if block.type == "tool_use" and block.name == "submit_grade":
            return block.input
    return None


def _build_grade_from_tool_input(
    data: dict,
    criteria: CriteriaConfig,
    student_name: str,
    late: bool,
) -> GradeResult:
    """Build a GradeResult from the structured tool-use JSON."""
    deductions = []
    for d in data.get("deductions", []):
        deductions.append(Deduction(
            category=d["category"],
            points=d["points"],
            reason=d["reason"],
            comment_key=d.get("comment_key", ""),
        ))

    # Compute score from deductions (authoritative — don't trust Claude's math)
    total_deducted = sum(
        d.points for d in deductions
        if is_criterion_active(d.category, criteria)
    )
    score = max(0.0, 30.0 - total_deducted)

    # Build comment from comment keys + positive feedback
    comment_keys = [d.comment_key for d in deductions if d.comment_key]
    opener_element = data.get("opener_element", "notes")
    comment = assemble_comment(opener_element, comment_keys)

    # Inject the positive feedback from Claude into the comment
    positive = data.get("positive_feedback", "")
    if positive:
        comment = positive + " " + comment

    # Build breakdown
    breakdown = {}
    for cat_key, cat_info in RUBRIC_CATEGORIES.items():
        if not is_criterion_active(cat_key, criteria):
            breakdown[cat_info["label"]] = "N/A"
            continue
        cat_deds = [d for d in deductions if d.category == cat_key]
        if cat_deds:
            total = sum(d.points for d in cat_deds)
            reasons = "; ".join(d.reason for d in cat_deds)
            breakdown[cat_info["label"]] = f"-{total} ({reasons})"
        else:
            breakdown[cat_info["label"]] = "OK"

    formatting_notes = data.get("formatting_notes", "")
    transcription_notes = data.get("transcription_notes", "")
    combined_notes = formatting_notes
    if transcription_notes:
        combined_notes = f"{formatting_notes} | Transcription: {transcription_notes}".strip(" |")

    whale_page = data.get("whale_sticker_page")

    return GradeResult(
        student_name=student_name,
        score=score,
        deductions=deductions,
        comment=comment,
        breakdown=breakdown,
        formatting_notes=combined_notes,
        whale_sticker_page=whale_page,
        late=late,
    )


# ---------------------------------------------------------------------------
# Legacy fallback parser (for older API versions or tool-use failures)
# ---------------------------------------------------------------------------

def _parse_legacy_response(
    response_text: str,
    criteria: CriteriaConfig,
    student_name: str,
    late: bool,
) -> GradeResult:
    """Parse Claude's free-text response as a fallback. Kept for resilience."""
    import re

    lines = response_text.strip().split("\n")

    deductions = []
    comment_keys = []
    opener_element = "notes"
    formatting_notes = ""
    whale_page = None

    for line in lines:
        line_stripped = line.strip()

        if line_stripped.startswith("WHALE_STICKER:"):
            val = line_stripped.split(":", 1)[1].strip().lower()
            if "present" in val:
                match = re.search(r"p\.?\s*(\d+)", val)
                if match:
                    whale_page = int(match.group(1))

        elif line_stripped.startswith("- ") and ":" in line_stripped:
            try:
                parts = line_stripped[2:].split(":", 1)
                category = parts[0].strip().lower().replace(" ", "_")
                rest = parts[1].strip()
                points_match = re.search(r"-(\d+\.?\d*)", rest)
                if points_match:
                    points = float(points_match.group(1))
                    deductions.append(Deduction(
                        category=category,
                        points=points,
                        reason=rest.strip(),
                    ))
            except (ValueError, IndexError):
                pass

        elif line_stripped.startswith("COMMENT_KEYS:"):
            keys_str = line_stripped.split(":", 1)[1].strip()
            comment_keys = [k.strip() for k in keys_str.split(",") if k.strip()]

        elif line_stripped.startswith("OPENER_ELEMENT:"):
            opener_element = line_stripped.split(":", 1)[1].strip().lower()
            if opener_element not in ("table", "graph", "diagram", "data", "notes"):
                opener_element = "notes"

        elif line_stripped.startswith("FORMATTING_NOTES:"):
            formatting_notes = line_stripped.split(":", 1)[1].strip()

    # Map comment keys to deductions if structured parsing failed
    if not deductions and comment_keys:
        key_to_deduction = {
            "WHALE_STAMP": ("whale_sticker", 5),
            "TOC": ("toc", 1),
            "PURPOSE": ("purpose", 3),
            "PURPOSE_FULL": ("purpose", 5),
            "LATE": ("on_time", 5),
            "NO_MM": ("materials_methods", 5),
            "NO_RESULTS": ("results", 5),
            "NO_GRAPH": ("graph_trendline", 5),
            "NO_AXES": ("graph_axes", 1),
            "NO_UNITS": ("graph_units", 1),
            "CALC_NO_STEPS": ("calc_steps", 2.5),
            "CALC_NO_EQ": ("calc_equations", 2.5),
            "CALC_ERRORS": ("calc_correct", 2),
            "CALC_MISSING": ("calc_values", 2),
            "NO_ANALYSIS": ("analysis", 7),
            "SHORT_ANALYSIS": ("analysis", 3),
        }
        for key in comment_keys:
            if key in key_to_deduction:
                cat, pts = key_to_deduction[key]
                deductions.append(Deduction(
                    category=cat,
                    points=pts,
                    reason=COMMENT_BANK.get(key, key),
                    comment_key=key,
                ))

    # Compute score from deductions
    total_deducted = sum(d.points for d in deductions)
    score = max(0.0, 30.0 - total_deducted)

    comment = assemble_comment(opener_element, comment_keys)

    breakdown = {}
    for cat_key, cat_info in RUBRIC_CATEGORIES.items():
        if not is_criterion_active(cat_key, criteria):
            breakdown[cat_info["label"]] = "N/A"
            continue
        cat_deds = [d for d in deductions if d.category == cat_key]
        if cat_deds:
            total = sum(d.points for d in cat_deds)
            breakdown[cat_info["label"]] = f"-{total}"
        else:
            breakdown[cat_info["label"]] = "OK"

    return GradeResult(
        student_name=student_name,
        score=score,
        deductions=deductions,
        comment=comment,
        breakdown=breakdown,
        formatting_notes=formatting_notes,
        whale_sticker_page=whale_page,
        late=late,
    )
