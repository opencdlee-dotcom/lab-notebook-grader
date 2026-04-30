"""
Learn-from-mistakes engine.

Tracks TA corrections to Claude's grading and persists them to a Markdown file.
On future grading runs, the lessons are injected into the Claude prompt so it
avoids repeating the same errors.

File location: ~/.lab-notebook-grader/grading_lessons.md
"""

import re
from datetime import datetime
from pathlib import Path

LESSONS_FILE = Path.home() / ".lab-notebook-grader" / "grading_lessons.md"
MAX_LESSONS = 50  # keep the file from growing unbounded


def _ensure_file():
    """Create the lessons file with a header if it doesn't exist."""
    LESSONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not LESSONS_FILE.exists():
        LESSONS_FILE.write_text(
            "# Grading Lessons Learned\n\n"
            "This file is auto-updated by the Lab Notebook Grader.\n"
            "Each entry records a correction the TA made to Claude's grading.\n"
            "These lessons are fed back to Claude on future grading runs.\n\n"
        )


def load_lessons() -> list[dict]:
    """
    Load lessons from the Markdown file.

    Returns a list of dicts with keys:
        date, student, claude_score, corrected_score, what_changed, ta_note
    """
    _ensure_file()
    text = LESSONS_FILE.read_text()

    lessons = []
    # Each lesson is a ## block
    blocks = re.split(r"^## ", text, flags=re.MULTILINE)
    for block in blocks[1:]:  # skip header
        lesson = {}
        lines = block.strip().split("\n")
        # First line is the title: "Lesson — <date>"
        title_match = re.search(r"(\d{4}-\d{2}-\d{2})", lines[0])
        lesson["date"] = title_match.group(1) if title_match else ""

        for line in lines:
            if line.startswith("- **Student:**"):
                lesson["student"] = line.split(":**", 1)[1].strip()
            elif line.startswith("- **Claude scored:**"):
                try:
                    lesson["claude_score"] = float(
                        re.search(r"([\d.]+)", line.split(":**", 1)[1]).group(1)
                    )
                except (AttributeError, ValueError):
                    lesson["claude_score"] = None
            elif line.startswith("- **Corrected to:**"):
                try:
                    lesson["corrected_score"] = float(
                        re.search(r"([\d.]+)", line.split(":**", 1)[1]).group(1)
                    )
                except (AttributeError, ValueError):
                    lesson["corrected_score"] = None
            elif line.startswith("- **What changed:**"):
                lesson["what_changed"] = line.split(":**", 1)[1].strip()
            elif line.startswith("- **TA note:**"):
                lesson["ta_note"] = line.split(":**", 1)[1].strip()

        if lesson.get("what_changed"):
            lessons.append(lesson)

    return lessons


def save_lesson(
    student_name: str,
    claude_score: float,
    corrected_score: float,
    what_changed: str,
    ta_note: str = "",
):
    """
    Append a new lesson to the Markdown file.

    Args:
        student_name: Student whose grade was corrected.
        claude_score: Score Claude originally gave.
        corrected_score: Score the TA set.
        what_changed: Description of what was wrong / what the TA changed.
        ta_note: Optional free-text note from the TA explaining the correction.
    """
    _ensure_file()

    date_str = datetime.now().strftime("%Y-%m-%d")

    entry = (
        f"\n## Lesson — {date_str}\n"
        f"- **Student:** {student_name}\n"
        f"- **Claude scored:** {claude_score}/30\n"
        f"- **Corrected to:** {corrected_score}/30\n"
        f"- **What changed:** {what_changed}\n"
    )
    if ta_note:
        entry += f"- **TA note:** {ta_note}\n"

    # Read existing content
    text = LESSONS_FILE.read_text()

    # Append new entry
    text += entry

    # Trim to MAX_LESSONS (keep most recent)
    blocks = re.split(r"(?=^## Lesson)", text, flags=re.MULTILINE)
    header = blocks[0]
    lesson_blocks = blocks[1:]
    if len(lesson_blocks) > MAX_LESSONS:
        lesson_blocks = lesson_blocks[-MAX_LESSONS:]
    text = header + "".join(lesson_blocks)

    LESSONS_FILE.write_text(text)


def build_lessons_prompt() -> str:
    """
    Build a prompt section from saved lessons for injection into Claude's
    grading prompt. Returns empty string if no lessons exist.
    """
    lessons = load_lessons()
    if not lessons:
        return ""

    # Take the most recent 15 lessons to keep prompt size reasonable
    recent = lessons[-15:]

    lines = [
        "\n\nLESSONS FROM PAST GRADING (avoid these mistakes):",
        "The TA has previously corrected the following grading errors. "
        "Learn from these and do NOT repeat them:\n",
    ]

    for i, lesson in enumerate(recent, 1):
        parts = [f"{i}. "]
        if lesson.get("what_changed"):
            parts.append(lesson["what_changed"])
        if lesson.get("ta_note"):
            parts.append(f" (TA note: {lesson['ta_note']})")
        if lesson.get("claude_score") is not None and lesson.get("corrected_score") is not None:
            diff = lesson["corrected_score"] - lesson["claude_score"]
            direction = "up" if diff > 0 else "down"
            parts.append(
                f" [Claude gave {lesson['claude_score']}, "
                f"TA corrected {direction} to {lesson['corrected_score']}]"
            )
        lines.append("".join(parts))

    return "\n".join(lines)


def detect_corrections(
    claude_score: float,
    corrected_score: float,
    claude_comment: str,
    edited_comment: str,
) -> str:
    """
    Compare Claude's original grade with the TA's edits and produce a
    human-readable summary of what changed.

    Returns empty string if nothing meaningful changed.
    """
    changes = []

    # Score change
    if abs(claude_score - corrected_score) >= 0.5:
        diff = corrected_score - claude_score
        direction = "raised" if diff > 0 else "lowered"
        changes.append(
            f"Score {direction} from {claude_score} to {corrected_score} "
            f"({'+' if diff > 0 else ''}{diff} pts)"
        )

    # Comment change — detect significant edits (not just whitespace)
    claude_clean = " ".join(claude_comment.split()).strip()
    edited_clean = " ".join(edited_comment.split()).strip()

    if claude_clean != edited_clean:
        # Find what was added or removed
        claude_sentences = set(
            s.strip() for s in re.split(r"[.!]\s+", claude_clean) if len(s.strip()) > 10
        )
        edited_sentences = set(
            s.strip() for s in re.split(r"[.!]\s+", edited_clean) if len(s.strip()) > 10
        )

        added = edited_sentences - claude_sentences
        removed = claude_sentences - edited_sentences

        if removed:
            changes.append(f"TA removed: {'; '.join(list(removed)[:3])}")
        if added:
            changes.append(f"TA added: {'; '.join(list(added)[:3])}")
        if not added and not removed and claude_clean != edited_clean:
            changes.append("Comment was edited by TA")

    return ". ".join(changes)
