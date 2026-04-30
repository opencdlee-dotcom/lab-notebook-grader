"""
Self-recovery loop for low-quality notebook pages.

Pipeline behavior:
  1. After the first grading pass, inspect every page + the GradeResult.
  2. If any page is low-quality OR the grader flagged pages OR the formatting
     notes mention scan defects, run an enhancement + transcription pass on
     the offending pages.
  3. The pipeline then re-grades once with the enhanced images and recovered
     transcriptions in place.

The recovery uses :mod:`handwriting_engine` directly:

* ``assess_image`` for quality scoring with concrete issue descriptions.
* ``enhance_image`` (smart/proven/adaptive) to repair contrast, blur, or
  faint ink in a writable temp copy.
* ``read_page`` to produce a fallback transcription that the second-pass
  grader can use as ground-truth context for hard-to-read regions.

The optional ``image_enhancement_engine`` package (forensic pipeline at
``VSCode Projects/image-enhancement-engine``) is *not* used: it isn't
installed in the hub's environment and its forensic chain-of-custody
overhead is wasted on a classroom grading workflow. The handwriting
engine's enhancement strategies cover the same needs (sharpen, contrast,
brighten, deskew, CLAHE) at a fraction of the runtime cost.

Public API:
    assess_page_quality(page) -> (ImageQuality, [issue_descriptions])
    recover_pages(pages, reasons) -> list[PageInfo]
    should_attempt_recovery(grade, pages) -> bool
"""

from __future__ import annotations

import copy
import logging
import os
import tempfile
from typing import Iterable

from .models import GradeResult, ImageQuality, PageInfo

logger = logging.getLogger(__name__)


# Recoverable scan-defect keywords that may appear in a grader's
# free-text formatting notes.
_RECOVERABLE_KEYWORDS = (
    "blurry",
    "blur",
    "rotated",
    "rotation",
    "sideways",
    "upside",
    "scan",
    "unclear",
    "illegible",
    "faint",
    "faded",
    "low contrast",
    "dark",
    "bright",
    "skew",
    "skewed",
    "hard to read",
    "cannot read",
    "couldn't read",
)


def _quality_from_string(label: str) -> ImageQuality:
    """Map handwriting_engine's string label back to the ImageQuality enum."""
    label = (label or "").lower()
    if label == "good":
        return ImageQuality.GOOD
    if label == "fair":
        return ImageQuality.FAIR
    return ImageQuality.POOR


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def assess_page_quality(page: PageInfo) -> tuple[ImageQuality, list[str]]:
    """Score a single page and return ``(quality, [issue_descriptions])``.

    Falls back to ``(GOOD, [])`` if the assessment library can't open the
    image — recovery is best-effort and should never crash a grade run.
    """
    path = page.enhanced_path or page.image_path
    if not path or not os.path.exists(path):
        return ImageQuality.POOR, ["missing_image"]

    try:
        from handwriting_engine import assess_image
    except Exception as exc:  # pragma: no cover — engine is a hard dep elsewhere
        logger.warning("assess_image unavailable, skipping quality check: %s", exc)
        return ImageQuality.GOOD, []

    try:
        result = assess_image(path)
    except Exception as exc:
        logger.warning("assess_image failed for %s: %s", path, exc)
        return ImageQuality.POOR, [f"assessment_error: {exc}"]

    quality = _quality_from_string(result.get("quality", "good"))
    issues = list(result.get("issues") or [])
    return quality, issues


def should_attempt_recovery(grade: GradeResult, pages: list[PageInfo]) -> bool:
    """Return True if anything in the first-pass result hints at a recoverable
    scan defect.

    Triggers:
      * any ``page.quality != GOOD``
      * any page in ``grade.pages_flagged_for_review``
      * ``grade.formatting_notes`` mentions a known scan-defect keyword
    """
    if any(p.quality != ImageQuality.GOOD for p in pages):
        return True

    if grade and grade.pages_flagged_for_review:
        return True

    notes = ((grade.formatting_notes if grade else "") or "").lower()
    if notes and any(keyword in notes for keyword in _RECOVERABLE_KEYWORDS):
        return True

    return False


def recover_pages(pages: list[PageInfo], reasons: list[str]) -> list[PageInfo]:
    """Run enhancement + handwriting OCR on flagged pages.

    Parameters
    ----------
    pages : list[PageInfo]
        The full first-pass page list. Pages whose quality is already
        ``GOOD`` are returned unchanged (deep-copied).
    reasons : list[str]
        Free-form list of reasons recovery was triggered. Logged for
        diagnostics; does not influence the per-page strategy.

    Returns
    -------
    list[PageInfo]
        A NEW list of PageInfo objects. For each page we attempted to
        recover, ``enhanced_path`` points to a fresh temp file and
        ``transcription`` holds the OCR fallback (empty string if the
        OCR step failed). The new list preserves order.
    """
    if not pages:
        return []

    if reasons:
        logger.info("recover_pages triggered: %s", "; ".join(reasons))

    # Deep-copy so we never mutate the caller's PageInfo objects.
    out: list[PageInfo] = [copy.deepcopy(p) for p in pages]

    # Per-page recovery is best-effort: if either enhance or read fails on
    # one page, fall through to the next page rather than aborting.
    for page in out:
        quality, issues = assess_page_quality(page)
        if quality == ImageQuality.GOOD and not page.confidence_notes:
            # Page was clean; nothing to do.
            page.quality = ImageQuality.GOOD
            continue

        page.quality = quality

        # 1. Enhancement
        enhanced_path = _enhance_page(page, issues)
        if enhanced_path:
            page.enhanced_path = enhanced_path

        # 2. Transcription on the (possibly enhanced) image
        transcription = _read_page_text(enhanced_path or page.image_path)
        if transcription:
            page.transcription = transcription

        # 3. Re-assess on the enhanced copy
        if enhanced_path:
            new_quality, new_issues = assess_page_quality(
                _replace_path(page, enhanced_path)
            )
            page.quality = new_quality
            if new_quality != ImageQuality.GOOD:
                page.confidence_notes = (
                    f"recovery_failed: {', '.join(new_issues) or 'still_low_quality'}"
                )
            else:
                page.confidence_notes = ""
        elif quality != ImageQuality.GOOD:
            # Couldn't enhance at all
            page.confidence_notes = (
                f"recovery_failed: {', '.join(issues) or 'enhancement_unavailable'}"
            )

    return out


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _replace_path(page: PageInfo, path: str) -> PageInfo:
    """Lightweight clone with a swapped path, used for re-assessment."""
    return PageInfo(
        page_number=page.page_number,
        image_path=path,
        orientation=page.orientation,
        content_type=page.content_type,
        quality=page.quality,
        enhanced_path=None,
        was_auto_rotated=page.was_auto_rotated,
        original_rotation=page.original_rotation,
        transcription=page.transcription,
        confidence_notes=page.confidence_notes,
    )


def _pick_strategy(issues: Iterable[str]) -> str:
    """Map issue tags from handwriting_engine.quality.assess_image to a
    handwriting_engine.enhance.enhance_image strategy."""
    issue_set = set(issues or [])
    if "faint_ink" in issue_set:
        return "proven"  # 15-20% improvement on faint handwriting
    if "blurry" in issue_set and "low_contrast" not in issue_set:
        return "smart"
    if issue_set & {"too_dark", "too_bright", "low_contrast"}:
        return "adaptive"
    if issue_set & {"skewed"}:
        return "smart"  # smart_enhance auto-deskews
    return "smart"


def _enhance_page(page: PageInfo, issues: list[str]) -> str | None:
    """Enhance a page into a fresh temp file. Returns the new path, or
    ``None`` if enhancement is unavailable or failed."""
    src = page.image_path
    if not src or not os.path.exists(src):
        return None

    try:
        from handwriting_engine import enhance_image
    except Exception as exc:
        logger.warning("enhance_image unavailable: %s", exc)
        return None

    suffix = os.path.splitext(src)[1] or ".jpg"
    fd, tmp_path = tempfile.mkstemp(prefix="recover_", suffix=suffix)
    os.close(fd)

    strategy = _pick_strategy(issues)
    try:
        return enhance_image(src, strategy=strategy, output_path=tmp_path)
    except Exception as exc:
        logger.warning(
            "enhance_image(%s, strategy=%s) failed: %s", src, strategy, exc
        )
        # Clean up the empty placeholder file
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        return None


def _read_page_text(path: str) -> str:
    """Try to OCR a page with handwriting_engine.read_page. Returns empty
    string on any failure (missing API key, network error, etc.)."""
    if not path:
        return ""
    try:
        from handwriting_engine import read_page
    except Exception as exc:
        logger.warning("read_page unavailable: %s", exc)
        return ""

    try:
        return read_page(path, auto_enhance=False) or ""
    except Exception as exc:
        # Missing API key, rate limit, etc. — recovery proceeds without OCR.
        logger.info("read_page failed for %s: %s", path, exc)
        return ""
