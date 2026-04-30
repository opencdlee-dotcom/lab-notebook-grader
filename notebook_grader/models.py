"""
Data models for the grading pipeline.

Generic image/page enums are imported from handwriting_engine.
Grading-specific dataclasses are defined locally.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

# --- Generic enums from engine ---
from handwriting_engine.models import (
    ImageQuality,
    PageOrientation,
)


# --- Grading-specific enums (not in engine) ---

class PageContentType(Enum):
    TITLE_PRELAB = "title_prelab"
    MATERIALS_METHODS = "materials_methods"
    RESULTS = "results"
    CALCULATIONS = "calculations"
    ANALYSIS_CONCLUSION = "analysis_conclusion"
    BLANK = "blank"
    UNKNOWN = "unknown"


# --- Grading-specific dataclasses ---

@dataclass
class PageInfo:
    """Information about a single page of a notebook submission."""
    page_number: int
    image_path: str
    orientation: PageOrientation = PageOrientation.NORMAL
    content_type: PageContentType = PageContentType.UNKNOWN
    section_label: str = ""
    has_whale_sticker: bool = False
    was_auto_rotated: bool = False
    original_rotation: int = 0
    quality: ImageQuality = ImageQuality.GOOD
    enhanced_path: Optional[str] = None
    transcription: str = ""
    confidence_notes: str = ""


@dataclass
class Deduction:
    """A single rubric deduction."""
    category: str
    points: float
    reason: str
    comment_key: str = ""  # Key into comment bank


@dataclass
class CriteriaConfig:
    """Which rubric criteria are active for this lab."""
    whale_stamp: bool = True
    graph_trendline_r2: bool = True
    graph_axes_labels: bool = True
    graph_units_on_axes: bool = True
    calculations: bool = True
    data_tables: bool = True

    # These always apply
    # pre-lab info, M&M, Results, Analysis/Conclusion, formatting


@dataclass
class GradeResult:
    """Complete grade output for one student."""
    student_name: str
    score: float  # out of 30
    max_score: float = 30.0
    deductions: list[Deduction] = field(default_factory=list)
    comment: str = ""
    breakdown: dict = field(default_factory=dict)
    formatting_notes: str = ""
    pages_flagged_for_review: list[int] = field(default_factory=list)
    whale_sticker_page: Optional[int] = None
    late: bool = False

    @property
    def is_blank(self) -> bool:
        return self.score == 0 and any(
            d.comment_key == "BLANK" for d in self.deductions
        )


@dataclass
class InstructorOverride:
    """An instructor/TA comment that overrides the normal grading flow.

    override_type:
        "zero"      — automatic 0 (student absent, etc.)
        "deduction" — flat point deduction from the final score
    """
    override_type: str  # "zero" or "deduction"
    score: Optional[float] = None  # explicit score (0 for "zero" type)
    deduction: float = 0  # points to deduct (for "deduction" type)
    reason: str = ""  # the original comment text
    author: str = ""  # who left the comment


@dataclass
class StudentSubmission:
    """A student's submission metadata."""
    student_name: str
    user_id: str = ""
    pdf_path: str = ""
    late: bool = False
    existing_score: Optional[float] = None
    has_existing_comment: bool = False
    submission_comments: list[dict] = field(default_factory=list)
    instructor_override: Optional[InstructorOverride] = None
    pages: list[PageInfo] = field(default_factory=list)
    grade: Optional[GradeResult] = None
