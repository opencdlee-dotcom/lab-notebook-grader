"""
PDF → graded notebook result.

Wraps the lab-notebook handwriting reader with the hub's PDF conversion
pipeline so callers can hand in a PDF path and get a GradeResult back.
"""

from __future__ import annotations

import logging
import os
import tempfile

from grader.pdf_reader import (
    cleanup_images,
    convert_pdf,
    get_page_count,
)
from grader.image_optimizer import get_adaptive_settings

from .chunking import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_THRESHOLD,
    merge_chunk_grades,
    plan_chunks,
    should_chunk,
)
from .handwriting_reader import grade_submission_with_claude
from .idea_forge import (
    brainstorm_alternative_grade,
    should_invoke_idea_forge,
)
from .models import CriteriaConfig, GradeResult, ImageQuality, PageInfo
from .recovery import (
    assess_page_quality,
    recover_pages,
    should_attempt_recovery,
)

logger = logging.getLogger(__name__)


def _build_pages(page_entries: list[dict]) -> list[PageInfo]:
    """Wrap converted-page entries from convert_pdf into PageInfo objects.

    handwriting_engine.pdf.convert_pdf returns dicts with
    {page_number, path, original_rotation, auto_corrected} and has
    already corrected page orientation in place.
    """
    pages: list[PageInfo] = []
    for entry in page_entries:
        pages.append(
            PageInfo(
                page_number=entry["page_number"],
                image_path=entry["path"],
                was_auto_rotated=bool(entry.get("auto_corrected", False)),
                original_rotation=int(entry.get("original_rotation") or 0),
            )
        )
    return pages


def _grade_pages(
    pages: list[PageInfo],
    *,
    api_key: str,
    criteria: CriteriaConfig,
    student_name: str,
    late: bool,
    model: str,
    progress_callback,
) -> GradeResult:
    """Grade a page list, chunking + merging when it exceeds the threshold.

    All callsites that send pages to Claude should go through here so
    the chunking policy stays in one place.
    """
    if should_chunk(len(pages), DEFAULT_CHUNK_THRESHOLD):
        chunks = plan_chunks(pages, DEFAULT_CHUNK_SIZE)
        logger.info(
            "Chunked grading for %s: %d pages → %d chunks of %d",
            student_name or "(unnamed)",
            len(pages),
            len(chunks),
            DEFAULT_CHUNK_SIZE,
        )
        chunk_grades: list[GradeResult] = []
        for idx, chunk_pages in enumerate(chunks, start=1):
            if progress_callback:
                progress_callback(
                    f"Grading chunk {idx}/{len(chunks)} ({len(chunk_pages)} pages)..."
                )
            cg = grade_submission_with_claude(
                api_key=api_key,
                pages=chunk_pages,
                criteria=criteria,
                student_name=student_name,
                late=late,
                model=model,
                progress_callback=progress_callback,
            )
            chunk_grades.append(cg)
        return merge_chunk_grades(
            chunk_grades, criteria, student_name=student_name, late=late
        )

    return grade_submission_with_claude(
        api_key=api_key,
        pages=pages,
        criteria=criteria,
        student_name=student_name,
        late=late,
        model=model,
        progress_callback=progress_callback,
    )


def _grade_is_confident(result: GradeResult) -> bool:
    """Heuristic: does the first-tier grade look trustworthy?

    Returns False when the grader itself signalled trouble (formatting
    notes, pages flagged for review, blank submission) or when the score
    landed in a borderline band where small misreads change the outcome
    (11–26 / 30, i.e. neither clearly passing nor clearly failing).

    Borderline-band rationale: clear-cut grades (≥27 or ≤10) are rarely
    flipped by a stronger model — Haiku already saw the obvious signal.
    The middle band is where misread digits, missed deductions, and
    ambiguous handwriting actually move the score, and that's where
    paying for Sonnet is worth it.
    """
    if (result.formatting_notes or "").strip():
        return False
    if result.pages_flagged_for_review:
        return False
    if getattr(result, "is_blank", False):
        return False
    score = float(getattr(result, "score", 0) or 0)
    if 11.0 <= score <= 26.0:
        return False
    return True


def _grade_with_tier(
    pages: list[PageInfo],
    *,
    api_key: str,
    criteria: CriteriaConfig,
    student_name: str,
    late: bool,
    model: str,
    tier_escalate_model: str | None,
    progress_callback,
) -> tuple[GradeResult, str]:
    """Run ``model`` first; escalate to ``tier_escalate_model`` only when
    confidence is low. Returns (result, effective_model) so downstream
    recovery / idea-forge sub-passes can reuse the same tier.
    """
    first = _grade_pages(
        pages,
        api_key=api_key,
        criteria=criteria,
        student_name=student_name,
        late=late,
        model=model,
        progress_callback=progress_callback,
    )
    if not tier_escalate_model or tier_escalate_model == model:
        return first, model
    if _grade_is_confident(first):
        logger.info(
            "Tier-1 grade confident (%s, score=%.1f) — skipping escalation to %s.",
            model, float(getattr(first, "score", 0) or 0), tier_escalate_model,
        )
        return first, model
    if progress_callback:
        progress_callback(
            f"Tier-1 ({model}) low-confidence — escalating to {tier_escalate_model}..."
        )
    logger.info(
        "Escalating from %s to %s for %s (score=%.1f, flagged=%d, notes=%r)",
        model, tier_escalate_model, student_name or "(unnamed)",
        float(getattr(first, "score", 0) or 0),
        len(first.pages_flagged_for_review or []),
        first.formatting_notes,
    )
    second = _grade_pages(
        pages,
        api_key=api_key,
        criteria=criteria,
        student_name=student_name,
        late=late,
        model=tier_escalate_model,
        progress_callback=progress_callback,
    )
    return second, tier_escalate_model


def grade_pdf(
    pdf_path: str,
    api_key: str,
    criteria: CriteriaConfig | None = None,
    student_name: str = "",
    late: bool = False,
    model: str = "claude-sonnet-4-20250514",
    progress_callback=None,
    tier_escalate_model: str | None = None,
) -> GradeResult:
    """Convert ``pdf_path`` to page images and grade with the lab-notebook engine.

    The image directory is created in the system tempdir and cleaned up
    after the call returns (success or failure).

    Tiered grading: when ``tier_escalate_model`` is set, ``model`` runs
    first and the result is only re-run on ``tier_escalate_model`` when
    confidence is low (see ``_grade_is_confident``). Set
    ``model="claude-haiku-4-5-20251001"`` and
    ``tier_escalate_model="claude-sonnet-4-5-20250929"`` to grade most
    submissions cheaply on Haiku and only pay for Sonnet on borderline
    or flagged ones.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(pdf_path)

    criteria = criteria or CriteriaConfig()

    output_dir = tempfile.mkdtemp(prefix="notebook_grader_")
    try:
        page_count = get_page_count(pdf_path)
        dpi, jpeg_quality, max_long_side = get_adaptive_settings(page_count)
        image_paths = convert_pdf(
            pdf_path,
            output_dir,
            dpi=dpi,
            jpeg_quality=jpeg_quality,
            max_long_side=max_long_side,
        )
        pages = _build_pages(image_paths)

        # Seed each page's quality from a cheap PIL-based assessment so the
        # recovery check below has signal even before Claude has flagged
        # anything. Best-effort: failures fall through to ImageQuality.GOOD.
        recovery_reasons: list[str] = []
        for p in pages:
            quality, issues = assess_page_quality(p)
            p.quality = quality
            if quality != ImageQuality.GOOD and issues:
                recovery_reasons.append(
                    f"page {p.page_number}: {', '.join(issues)}"
                )

        if progress_callback:
            progress_callback(f"Converted {len(pages)} pages, sending to Claude...")

        # _grade_pages handles chunking + merging when pages exceed the
        # threshold. _grade_with_tier wraps that with a Haiku-first /
        # confidence-gated escalation when tier_escalate_model is set;
        # when it isn't, behaviour is identical to a direct _grade_pages
        # call. effective_model is the tier the first-pass actually used,
        # so recovery / idea-forge stay on the same tier instead of
        # silently falling back to the cheap one.
        first_pass, effective_model = _grade_with_tier(
            pages,
            api_key=api_key,
            criteria=criteria,
            student_name=student_name,
            late=late,
            model=model,
            tier_escalate_model=tier_escalate_model,
            progress_callback=progress_callback,
        )

        # Single-shot recovery loop. We never retry more than once, even
        # if the second pass still looks bad — at that point the pages go
        # to a human anyway.
        if not should_attempt_recovery(first_pass, pages):
            result = first_pass
            recovered_pages = pages
        else:
            if progress_callback:
                progress_callback(
                    "Low-quality pages detected — running enhancement + re-grade..."
                )
            logger.info(
                "Recovery triggered for %s (flagged=%s, notes=%r)",
                student_name or pdf_path,
                first_pass.pages_flagged_for_review,
                first_pass.formatting_notes,
            )

            recovered_pages = recover_pages(pages, recovery_reasons)
            # Recovery second-pass also goes through _grade_pages so a
            # large recovered submission still chunks safely.
            second_pass = _grade_pages(
                recovered_pages,
                api_key=api_key,
                criteria=criteria,
                student_name=student_name,
                late=late,
                model=effective_model,
                progress_callback=progress_callback,
            )

            # Stamp the result so callers can tell recovery ran. Append rather
            # than overwrite — the grader's own notes may already be there.
            marker = "[recovery_attempted]"
            if marker not in (second_pass.formatting_notes or ""):
                second_pass.formatting_notes = (
                    f"{second_pass.formatting_notes} {marker}".strip()
                )
            result = second_pass

        # Idea-forge fallback: when standard grading produced suspicious
        # output (zero score, all-rubric-items deduction, paradox), try one
        # lateral re-read with brainstorming framing. Keep the higher score
        # — idea-forge only wins when it actually uncovered missed evidence.
        if should_invoke_idea_forge(result):
            if progress_callback:
                progress_callback(
                    "Standard pass looks suspicious; running idea-forge brainstorm..."
                )
            logger.info(
                "Idea-forge invoked for %s (score=%s, deductions=%d)",
                student_name or pdf_path,
                result.score,
                len(result.deductions),
            )
            alt = brainstorm_alternative_grade(
                api_key=api_key,
                pages=recovered_pages,
                original_grade=result,
                criteria=criteria,
                student_name=student_name,
                model=effective_model,
            )
            if alt is not None and alt.score > result.score:
                result = alt

        return result
    finally:
        cleanup_images(output_dir)
