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
    detect_and_fix_orientation,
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


def _build_pages(image_paths: list[str]) -> list[PageInfo]:
    """Wrap a list of converted image paths into PageInfo objects."""
    pages: list[PageInfo] = []
    for i, path in enumerate(image_paths, start=1):
        rotated_path, original_rotation, was_rotated = detect_and_fix_orientation(path)
        pages.append(
            PageInfo(
                page_number=i,
                image_path=rotated_path or path,
                was_auto_rotated=was_rotated,
                original_rotation=original_rotation,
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


def grade_pdf(
    pdf_path: str,
    api_key: str,
    criteria: CriteriaConfig | None = None,
    student_name: str = "",
    late: bool = False,
    model: str = "claude-sonnet-4-20250514",
    progress_callback=None,
) -> GradeResult:
    """Convert ``pdf_path`` to page images and grade with the lab-notebook engine.

    The image directory is created in the system tempdir and cleaned up
    after the call returns (success or failure).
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
        # threshold (see chunking.DEFAULT_CHUNK_THRESHOLD).
        first_pass = _grade_pages(
            pages,
            api_key=api_key,
            criteria=criteria,
            student_name=student_name,
            late=late,
            model=model,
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
                model=model,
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
                model=model,
            )
            if alt is not None and alt.score > result.score:
                result = alt

        return result
    finally:
        cleanup_images(output_dir)
