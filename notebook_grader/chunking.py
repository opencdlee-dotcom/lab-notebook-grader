"""
Page chunking + result merging for the lab-notebook grader.

The notebook rubric is global — a category like "purpose" applies to
the whole submission, not a single page. So when a 30-page notebook is
split into chunks for safe API/browser limits, each chunk grades the
whole rubric against only the pages it sees, then we merge.

Merge strategy (charitable):
    For each rubric category, take the MINIMUM deduction across chunks.
    Rationale: if any chunk found the rubric item present (deduction = 0),
    the student satisfied it somewhere in the notebook — we trust the
    chunk that found it.

Whale-sticker page is special: any chunk that found it wins the page
number. ``pages_flagged_for_review`` and ``formatting_notes`` are
unioned. ``is_blank`` requires *all* chunks to be blank.

Why chunking matters:
    * claude.ai web UI caps file uploads per message (~5-10 typically).
    * Each Read-tool call in the CLI path consumes context.
    * Large image batches in the SDK path can hit per-request token
      limits or the API's image-count limit.
"""

from __future__ import annotations

import logging
from typing import Iterable

from .models import CriteriaConfig, Deduction, GradeResult, PageInfo
from .rubric import (
    COMMENT_BANK,
    RUBRIC_CATEGORIES,
    assemble_comment,
    is_criterion_active,
)

logger = logging.getLogger(__name__)


# Default pages-per-chunk cap. Tuned for the Playwright path's
# claude.ai upload limits; CLI/SDK paths can handle more but the same
# value keeps merging logic consistent.
DEFAULT_CHUNK_SIZE = 8

# Threshold for triggering chunked grading. Submissions at or below
# this go through the single-call path.
DEFAULT_CHUNK_THRESHOLD = 10


def should_chunk(page_count: int, threshold: int = DEFAULT_CHUNK_THRESHOLD) -> bool:
    """Return True iff the submission has more pages than ``threshold``."""
    return page_count > threshold


def plan_chunks(
    pages: list[PageInfo],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> list[list[PageInfo]]:
    """Split pages sequentially into fixed-size chunks.

    Sequential chunking is the right call for lab notebooks because pages
    are bound chronologically (title → procedure → results → analysis).
    A page-by-page survey would be more elegant but doubles cost.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    return [pages[i : i + chunk_size] for i in range(0, len(pages), chunk_size)]


def merge_chunk_grades(
    chunk_grades: list[GradeResult],
    criteria: CriteriaConfig,
    student_name: str = "",
    late: bool = False,
) -> GradeResult:
    """Merge per-chunk GradeResults into a single submission-level grade.

    Per-category strategy: take the chunk with the MIN deduction for that
    category. The chunk with min deduction is the "most charitable" /
    "saw the item present", so we trust it.

    All-zero category → no deduction recorded.
    All-positive → keep the smallest deduction (most credit) plus its
    reason and comment_key, so the assembled comment stays grounded.
    """
    if not chunk_grades:
        return GradeResult(
            student_name=student_name,
            score=0,
            deductions=[Deduction("complete_doc", 30, "No chunks graded", "BLANK")],
            comment=COMMENT_BANK["BLANK"],
            late=late,
        )

    # Build per-category candidate lists across all chunks.
    by_cat: dict[str, list[Deduction]] = {}
    for chunk in chunk_grades:
        for d in chunk.deductions:
            by_cat.setdefault(d.category, []).append(d)
        # Categories not deducted in this chunk are implicit zeros — track
        # so the min(deduction) calculation knows the chunk DIDN'T penalize.
        chunk_categories = {d.category for d in chunk.deductions}
        for cat in RUBRIC_CATEGORIES:
            if cat not in chunk_categories:
                by_cat.setdefault(cat, []).append(
                    Deduction(category=cat, points=0.0, reason="(not deducted in chunk)", comment_key="")
                )

    merged_deductions: list[Deduction] = []
    for cat in RUBRIC_CATEGORIES:
        candidates = by_cat.get(cat, [])
        if not candidates:
            continue
        # Charitable merge: pick the deduction with the LOWEST point value.
        winner = min(candidates, key=lambda d: d.points)
        if winner.points > 0:
            merged_deductions.append(winner)

    # Compute the merged score from active deductions only.
    total_deducted = sum(
        d.points for d in merged_deductions if is_criterion_active(d.category, criteria)
    )
    score = max(0.0, 30.0 - total_deducted)

    # Assemble breakdown for transparency.
    breakdown: dict[str, str] = {}
    for cat_key, cat_info in RUBRIC_CATEGORIES.items():
        if not is_criterion_active(cat_key, criteria):
            breakdown[cat_info["label"]] = "N/A"
            continue
        cat_deds = [d for d in merged_deductions if d.category == cat_key]
        if cat_deds:
            total = sum(d.points for d in cat_deds)
            reasons = "; ".join(d.reason for d in cat_deds)
            breakdown[cat_info["label"]] = f"-{total} ({reasons})"
        else:
            breakdown[cat_info["label"]] = "OK"

    # Comment from the merged deductions — preserve user's voice/style.
    comment_keys = [d.comment_key for d in merged_deductions if d.comment_key]
    opener = "notes"
    comment = assemble_comment(opener, comment_keys, vary=True)

    # Whale stamp: any chunk that found it wins the page number.
    whale_pages = [g.whale_sticker_page for g in chunk_grades if g.whale_sticker_page]
    whale_page = whale_pages[0] if whale_pages else None

    # Flagged pages: union across chunks.
    flagged: list[int] = []
    for g in chunk_grades:
        for p in g.pages_flagged_for_review or []:
            if p not in flagged:
                flagged.append(p)

    # Formatting notes: concatenate (deduplicated) across chunks plus a
    # marker noting that the result came from a chunked grade so the
    # approval UI can show why it has multi-source feedback.
    notes_set: list[str] = []
    for g in chunk_grades:
        if g.formatting_notes and g.formatting_notes not in notes_set:
            notes_set.append(g.formatting_notes)
    chunked_marker = f"[chunked_grade: {len(chunk_grades)} chunks merged]"
    if chunked_marker not in notes_set:
        notes_set.append(chunked_marker)
    formatting_notes = " | ".join(notes_set)

    # is_blank only if every chunk was blank.
    all_blank = all(getattr(g, "is_blank", False) for g in chunk_grades)

    merged = GradeResult(
        student_name=student_name,
        score=score,
        deductions=merged_deductions,
        comment=comment,
        breakdown=breakdown,
        formatting_notes=formatting_notes,
        whale_sticker_page=whale_page,
        pages_flagged_for_review=flagged,
        late=late,
    )

    if all_blank:
        # Surface the BLANK status by injecting the canonical deduction
        # so callers' is_blank check still fires.
        merged.deductions = [Deduction("complete_doc", 30, "All chunks blank", "BLANK")]
        merged.score = 0
        merged.comment = COMMENT_BANK["BLANK"]

    logger.info(
        "Merged %d chunks → score=%.1f, deductions=%d (categories: %s)",
        len(chunk_grades),
        merged.score,
        len(merged.deductions),
        sorted({d.category for d in merged.deductions}),
    )
    return merged
