"""
S4 — Professor OS feedback loop (grader-side).

Consumes a handwriting_engine ConsensusResult, picks low-confidence regions for
human review, captures the instructor's corrections, and writes them back to
the engine's benchmark DB via record_correction(). Per-writer accuracy then
compounds across grading sessions.

Opt-in. The pipeline does not call into this module — set
LABGRADER_REVIEW_CORRECTIONS=1 and invoke run_review_session() (or `python -m
notebook_grader.feedback_loop ...`). With the flag off, importing this module
is a no-op and the grader's output is bit-identical to pre-S4
(satisfies S4-SPEC criterion #7).

Design notes:

* extract_review_targets / make_writer_id / record_corrections take pure
  arguments and avoid hidden globals so the orchestrator and the unit tests
  share the same code path.
* run_review_session takes injectable ``reader``, ``prompter`` and ``conn``
  hooks. Tests pass fakes; real callers omit them and the defaults call into
  handwriting_engine.
* The CLI (``python -m notebook_grader.feedback_loop``) is the v0 capture UX
  per the S4-SPEC risk-table: GUI panel is queued as a follow-up.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


REVIEW_ENABLED_ENV = "LABGRADER_REVIEW_CORRECTIONS"
REVIEW_THRESHOLD_ENV = "LABGRADER_REVIEW_THRESHOLD"
DEFAULT_THRESHOLD = 0.7
DEFAULT_SOURCE = "labgrader"

# Mirrors handwriting_engine.cli._extract_alt_markers — the engine's helper is
# private so we recompile rather than import a leading-underscore symbol.
_ALT_MARKER_RE = re.compile(r"\[\?alt:\s*([^\]]+)\]")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


@dataclass
class ReviewTarget:
    """One reviewable region surfaced from a low-confidence engine read."""

    image_path: str
    original_text: str
    confidence: float
    confidence_level: str = "LOW"
    alt_markers: list[dict] = field(default_factory=list)
    disagreements: list[str] = field(default_factory=list)
    region_label: str = ""
    corrected_text: Optional[str] = None
    accepted: bool = False  # True when instructor confirmed engine output is correct

    @property
    def has_response(self) -> bool:
        """True after the instructor either accepted or supplied a correction."""
        return self.accepted or self.corrected_text is not None

    @property
    def text_to_record(self) -> Optional[str]:
        """The string the engine should treat as ground truth, or None to skip."""
        if self.accepted:
            return self.original_text
        return self.corrected_text


def is_review_enabled(env: Optional[dict] = None) -> bool:
    """Return True iff the opt-in env var is truthy. Defaults to os.environ."""
    env = os.environ if env is None else env
    raw = env.get(REVIEW_ENABLED_ENV, "")
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def env_threshold(env: Optional[dict] = None) -> float:
    env = os.environ if env is None else env
    raw = env.get(REVIEW_THRESHOLD_ENV, "")
    if not raw:
        return DEFAULT_THRESHOLD
    try:
        return float(raw)
    except ValueError:
        return DEFAULT_THRESHOLD


def extract_alt_markers(text: str) -> list[dict]:
    """Pull ``[?alt: a/b]`` tokens out of consensus text into a structured list."""
    markers: list[dict] = []
    for match in _ALT_MARKER_RE.finditer(text or ""):
        alts = [a.strip() for a in match.group(1).split("/") if a.strip()]
        markers.append({"raw": match.group(0), "alternatives": alts})
    return markers


def make_writer_id(*, course: str, student_id: str, prefix: str = "prof") -> str:
    """Map (course, student_id) to the engine's writer_id namespace.

    Format: ``{prefix}-{course-slug}-{student-slug}``. Both course and
    student_id are slugified (lowercased, non-alphanumeric runs collapsed to
    ``-``) so an instructor can pass natural strings like "BIO 101" /
    "Jane Doe" without poisoning the engine schema.
    """
    if not course or not student_id:
        raise ValueError("course and student_id are required")
    course_slug = _slugify(course)
    student_slug = _slugify(student_id)
    if not course_slug or not student_slug:
        raise ValueError(
            f"course/student_id slugified to empty: course={course!r} student={student_id!r}"
        )
    return f"{prefix}-{course_slug}-{student_slug}"


def _slugify(text: str) -> str:
    return _SLUG_RE.sub("-", text.strip().lower()).strip("-")


def extract_review_targets(
    consensus: Any,
    *,
    image_path: str,
    threshold: float = DEFAULT_THRESHOLD,
    region_label: str = "",
) -> list[ReviewTarget]:
    """Decide whether ``consensus`` warrants human review and yield one target.

    Trigger conditions (any one is sufficient):
    * confidence below ``threshold``
    * confidence_level reported as "LOW"
    * ``[?alt: ...]`` markers in the text
    * non-empty ``disagreements`` list

    Returns a list (length 0 or 1) so callers that aggregate per-page can
    flatten without special-casing. Future per-line splitting is a separate
    change; today the engine emits one ConsensusResult per image.
    """
    if consensus is None:
        return []

    text = getattr(consensus, "text", "") or ""
    confidence = float(getattr(consensus, "confidence", 0.0) or 0.0)
    confidence_level = getattr(consensus, "confidence_level", "HIGH") or "HIGH"
    disagreements = list(getattr(consensus, "disagreements", []) or [])
    alt_markers = extract_alt_markers(text)

    triggers_review = (
        confidence < threshold
        or confidence_level.upper() == "LOW"
        or bool(alt_markers)
        or bool(disagreements)
    )
    if not triggers_review:
        return []

    return [
        ReviewTarget(
            image_path=image_path,
            original_text=text,
            confidence=confidence,
            confidence_level=confidence_level,
            alt_markers=alt_markers,
            disagreements=disagreements,
            region_label=region_label or os.path.basename(image_path),
        )
    ]


def prompt_corrections_cli(
    targets: list[ReviewTarget],
    *,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[..., None] = print,
) -> list[ReviewTarget]:
    """Walk the targets, asking the instructor to accept-or-correct each one.

    Input semantics (per target):
    * empty / "y" / "yes" / "accept"  -> accept engine output as ground truth
    * "s" / "skip"                   -> skip (no row written)
    * "q" / "quit"                   -> stop early; remaining targets untouched
    * anything else                  -> treated as the corrected transcription
    """
    for idx, target in enumerate(targets, 1):
        print_fn("")
        print_fn(f"--- Review {idx}/{len(targets)}: {target.region_label} ---")
        print_fn(f"Image: {target.image_path}")
        print_fn(
            f"Confidence: {target.confidence:.2f} ({target.confidence_level})"
        )
        if target.disagreements:
            print_fn(f"Disagreements: {target.disagreements}")
        if target.alt_markers:
            alts = [m["alternatives"] for m in target.alt_markers]
            print_fn(f"Alt markers: {alts}")
        print_fn(f"Engine read: {target.original_text!r}")
        prompt = "Accept (Enter/y), correct (type new text), skip (s), quit (q): "
        try:
            raw = input_fn(prompt)
        except EOFError:
            break
        cmd = raw.strip()
        low = cmd.lower()
        if low in {"q", "quit"}:
            break
        if low in {"s", "skip"}:
            continue
        if cmd == "" or low in {"y", "yes", "accept"}:
            target.accepted = True
            continue
        target.corrected_text = cmd
    return targets


def record_corrections(
    targets: list[ReviewTarget],
    *,
    writer_id: str,
    conn: Any,
    source: str = DEFAULT_SOURCE,
) -> int:
    """Persist instructor responses via handwriting_engine.record_correction.

    Skips targets where the instructor neither accepted nor corrected.
    Returns the number of corrections rows written.
    """
    from handwriting_engine.benchmark.db import record_correction

    written = 0
    for target in targets:
        text = target.text_to_record
        if text is None:
            continue
        record_correction(
            conn,
            image_path=target.image_path,
            writer_id=writer_id,
            corrected_text=text,
            original_vlm_text=target.original_text,
            confidence=target.confidence,
            source=source,
        )
        written += 1
    return written


def _default_reader(image_path: str) -> Any:
    """Engine call used by run_review_session when no reader is injected."""
    from handwriting_engine import read_with_consensus

    return read_with_consensus(image_path, strategy="vote")


def run_review_session(
    *,
    image_path: str,
    course: str,
    student_id: str,
    db_path: Optional[str] = None,
    threshold: Optional[float] = None,
    source: str = DEFAULT_SOURCE,
    reader: Optional[Callable[[str], Any]] = None,
    prompter: Optional[Callable[[list[ReviewTarget]], list[ReviewTarget]]] = None,
    conn: Any = None,
    env: Optional[dict] = None,
) -> int:
    """End-to-end: read → detect → prompt → record. Returns rows written.

    Returns 0 (no-op) when LABGRADER_REVIEW_CORRECTIONS is not enabled — this
    is the structural guarantee behind S4-SPEC criterion #7.

    Injection points (``reader``, ``prompter``, ``conn``) exist so tests can
    avoid hitting a real VLM and the real ``~/.handwriting-engine/`` path.
    """
    if not is_review_enabled(env):
        return 0

    use_threshold = env_threshold(env) if threshold is None else threshold
    use_reader = reader or _default_reader
    use_prompter = prompter or prompt_corrections_cli

    consensus = use_reader(image_path)
    targets = extract_review_targets(
        consensus, image_path=image_path, threshold=use_threshold
    )
    if not targets:
        return 0

    answered = use_prompter(targets)
    writer_id = make_writer_id(course=course, student_id=student_id)

    owns_conn = conn is None
    if owns_conn:
        from handwriting_engine.benchmark.db import get_connection

        conn = get_connection(db_path)
    try:
        return record_corrections(answered, writer_id=writer_id, conn=conn, source=source)
    finally:
        if owns_conn:
            conn.close()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m notebook_grader.feedback_loop",
        description=(
            "Review low-confidence handwriting reads on a single image and "
            "write the instructor's corrections back to the handwriting-engine "
            "benchmark DB."
        ),
    )
    parser.add_argument("image", help="Path to a page image (PNG/JPEG)")
    parser.add_argument("--course", required=True, help="Course identifier (e.g. 'bio101')")
    parser.add_argument("--student", required=True, help="Student identifier")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=f"Confidence threshold (default {DEFAULT_THRESHOLD} or ${REVIEW_THRESHOLD_ENV})",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Override engine benchmark.db path (default ~/.handwriting-engine/benchmark.db)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=f"Run even when ${REVIEW_ENABLED_ENV} is not set",
    )
    args = parser.parse_args(argv)

    env: Optional[dict] = None
    if args.force:
        env = dict(os.environ)
        env[REVIEW_ENABLED_ENV] = "1"

    written = run_review_session(
        image_path=args.image,
        course=args.course,
        student_id=args.student,
        db_path=args.db,
        threshold=args.threshold,
        env=env,
    )
    print(f"Recorded {written} correction(s).")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
