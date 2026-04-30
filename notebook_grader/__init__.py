"""Lab notebook grader — 30-pt deduction-based rubric with comment bank.

Ported from VSCode Projects/professor/LabNoteBookGrader/grader/.

Public surface:
    grade_pdf()             — convert PDF → pages → grade with Claude
    GradeResult, Deduction, CriteriaConfig (dataclasses)
    RUBRIC_CATEGORIES, COMMENT_BANK_VARIANTS
"""

from .models import (
    CriteriaConfig,
    Deduction,
    GradeResult,
    InstructorOverride,
    PageInfo,
    StudentSubmission,
)
from .rubric import (
    COMMENT_BANK,
    COMMENT_BANK_VARIANTS,
    RUBRIC_CATEGORIES,
    apply_override,
    assemble_comment,
    build_override_result,
    compute_grade,
    format_grade_output,
    get_comment,
    get_criteria_menu,
    is_criterion_active,
)
from .pipeline import grade_pdf

__all__ = [
    "CriteriaConfig",
    "Deduction",
    "GradeResult",
    "InstructorOverride",
    "PageInfo",
    "StudentSubmission",
    "COMMENT_BANK",
    "COMMENT_BANK_VARIANTS",
    "RUBRIC_CATEGORIES",
    "apply_override",
    "assemble_comment",
    "build_override_result",
    "compute_grade",
    "format_grade_output",
    "get_comment",
    "get_criteria_menu",
    "is_criterion_active",
    "grade_pdf",
]
