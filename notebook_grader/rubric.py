"""
30-point deduction-based rubric engine with comment bank.
Ported from both grade-lab-notebook and canvas-notebook-grader skills.
"""

import random

from .models import CriteriaConfig, Deduction, GradeResult


# ---------------------------------------------------------------------------
# Comment Bank — verbatim text snippets, rotated for variety
# ---------------------------------------------------------------------------

# Opener variants keyed by element type. One is picked at random per student.
OPENER_VARIANTS = {
    "table": [
        "Nice work on your table.",
        "Your data table was well-organized.",
        "Good job laying out your data table clearly.",
        "Your table was neat and easy to follow.",
    ],
    "graph": [
        "Nice work on your graph.",
        "Your graph looked great.",
        "Good job on the graph presentation.",
        "Your graphing was well done.",
    ],
    "diagram": [
        "Nice work on your diagram.",
        "Your diagram was clear and well-labeled.",
        "Good job on the diagram.",
    ],
    "data": [
        "Nice work on your data.",
        "Your data collection was thorough.",
        "Good job recording your data.",
        "Your data section was well done.",
    ],
    "notes": [
        "Nice work on your notes.",
        "Your notebook was well-organized.",
        "Good job on your write-up.",
        "Your notes were thorough.",
    ],
}

# Perfect score variants
PERFECT_VARIANTS = [
    "Great job! Keep up the excellent work.",
    "Excellent work, keep it up!",
    "Perfect score, well done!",
    "Outstanding notebook, keep up the great work.",
]

# Deduction comments — each key can have multiple variants.
# The first variant is the "canonical" one used by default.
COMMENT_BANK_VARIANTS = {
    "WHALE_STAMP": [
        "Missing whale stamp. (-5)",
        "No whale stamp found, please make sure to get your pre-lab stamped before class. (-5)",
    ],
    "TOC": [
        "Missing table of contents. (-1)",
        "Please include a table of contents. (-1)",
    ],
    "PURPOSE": [
        "Missing purpose. (-3)",
    ],
    "PURPOSE_FULL": [
        "Missing purpose of experiment. (-5)",
        "No purpose statement found. Please write a clear purpose for your experiment. (-5)",
    ],
    "LATE": [
        "Late submission. (-5)",
    ],
    "NO_MM": [
        "Missing M&M. (-5)",
        "Missing Materials & Methods section. Please include your procedure in your own words. (-5)",
    ],
    "NO_RESULTS": [
        "Missing results. (-5)",
        "No results section found. Please include your data and observations. (-5)",
    ],
    "NO_GRAPH": [
        "Missing graph with trendline/R\u00b2. (-5)",
        "Please include a graph with a trendline and R\u00b2 value. (-5)",
    ],
    "NO_AXES": [
        "Label graph axes. (-1)",
        "Please label your graph axes. (-1)",
    ],
    "NO_UNITS": [
        "Include units on axes. (-1)",
        "Please add units to your graph axes. (-1)",
    ],
    "CALC_NO_STEPS": [
        "Show step-by-step work. (-2.5)",
        "Please show your calculation work step by step. (-2.5)",
    ],
    "CALC_NO_EQ": [
        "Write out equations before plugging in. (-2.5)",
        "Please write out the equation first, then plug in your values. (-2.5)",
    ],
    "CALC_ERRORS": [
        "Math errors, followed your mistake through. (-2)",
        "There were math errors in your calculations. I followed your mistake through so I only took off 2 points. (-2)",
    ],
    "CALC_MISSING": [
        "Missing required values. (-2)",
        "Some required calculation values were missing. (-2)",
    ],
    "NO_ANALYSIS": [
        "Missing analysis/conclusion. For full credit, please write at least one full paragraph that covers: (1) what you observed and whether your results matched your hypothesis, (2) a scientific explanation for why your results occurred, (3) specific references to your data or graphs (e.g., actual numbers or trends), and (4) sources of error and how you could improve the experiment. (-7)",
        "No conclusion/analysis section found. A complete analysis should include what you observed, a scientific explanation of your results, references to specific data values or graph trends, and a discussion of potential sources of error and improvements. Please make sure to include this section — it is worth 7 points. (-7)",
        "Your conclusion/analysis is missing. Please write a full paragraph addressing: what happened during the experiment and whether it matched expectations, a scientific reasoning for your results, at least one specific number or trend from your data, and what could be improved or what errors may have affected your results. (-7)",
    ],
    "SHORT_ANALYSIS": [
        "Your analysis/conclusion was too brief. Please expand it to cover: (1) what you observed and whether your results matched your hypothesis, (2) a scientific explanation for why your results occurred, (3) specific references to your data (e.g., actual values or graph trends), and (4) sources of error and possible improvements. A strong conclusion is at least half a page. (-3)",
        "Your conclusion was too short. A complete analysis should be at least half a page and include what you observed, a scientific explanation for your results, specific data references (numbers or graph trends), and a discussion of error sources and improvements. (-3)",
        "The conclusion/analysis section needs more depth. Make sure to explain the science behind your results, reference specific values from your data or graph, and discuss what went well and what could be improved. (-3)",
    ],
    "THIN_ANALYSIS": [
        "Good start on your conclusion! To make it stronger, try to reference specific numbers or trends from your data/graph, and explain the scientific reasoning behind why your results turned out the way they did. Adding a sentence on sources of error or how you could improve the experiment would also help.",
        "You had a solid start on your analysis. I'd love to see you reference specific data values or graph trends to support your conclusions, and dig a little deeper into the scientific explanation for your results. A brief mention of possible sources of error would round it out nicely.",
        "Nice attempt at the conclusion. To push it further, reference actual numbers from your data, explain the science behind what you observed, and consider what sources of error may have affected your results and how you could address them next time.",
    ],
    "FORMAT_WARNING": [
        "PLEASE MAKE SURE THE FILE IS IN PROPER ORIENTATION AND PLEASE USE CAMSCANNER OR ADOBE SCANNER. POINTS WILL BE DEDUCTED NEXT TIME.",
    ],
    "BLANK": [
        "Please resubmit. This is a blank document. I will allow you to resubmit. If this happens again it will be graded as a 0.",
    ],
    "RESUBMIT": [
        "Please resubmit with everything. You are missing everything. Next time this will be your grade or you will take a 50% point deduction.",
    ],
    "ABSENT": [
        "Automatic 0 — student was not present for this lab.",
        "Student absent. Automatic 0.",
    ],
    "INSTRUCTOR_DEDUCTION": [
        "Instructor deduction: -{points} points.",
    ],
    "PERFECT": PERFECT_VARIANTS,
    "MATH_FOLLOWED": [
        "I followed your mistake all the way through so I only took off 2 points.",
    ],
}

# Flat lookup (first variant = canonical) for backward compatibility
COMMENT_BANK = {key: variants[0] for key, variants in COMMENT_BANK_VARIANTS.items()}
COMMENT_BANK["OPENER"] = "Nice work on your {element}."

# Opener element options
OPENER_ELEMENTS = ["table", "graph", "diagram", "data", "notes"]


def get_comment(key: str, vary: bool = False, **kwargs) -> str:
    """
    Get a comment from the bank.

    Args:
        key: Comment bank key.
        vary: If True, pick a random variant instead of the canonical one.
        **kwargs: Format parameters (e.g. element="table" for OPENER).
    """
    if key == "OPENER" and "element" in kwargs:
        element = kwargs["element"]
        if vary and element in OPENER_VARIANTS:
            return random.choice(OPENER_VARIANTS[element])
        return f"Nice work on your {element}."

    variants = COMMENT_BANK_VARIANTS.get(key)
    if not variants:
        return ""

    text = random.choice(variants) if vary else variants[0]

    if kwargs:
        try:
            text = text.format(**kwargs)
        except (KeyError, IndexError):
            pass
    return text


def assemble_comment(
    opener_element: str,
    deduction_keys: list[str],
    positive_feedback: str = "",
    vary: bool = True,
) -> str:
    """
    Assemble a full comment from the comment bank.

    Args:
        opener_element: one of table/graph/diagram/data/notes
        deduction_keys: list of comment bank keys for deductions applied
        positive_feedback: specific compliment from Claude (if available)
        vary: if True, use random comment variants for natural variety
    """
    parts = []

    # Use Claude's specific positive feedback if provided, otherwise use opener
    if positive_feedback:
        parts.append(positive_feedback)
    else:
        parts.append(get_comment("OPENER", vary=vary, element=opener_element))

    if not deduction_keys:
        parts.append(get_comment("PERFECT", vary=vary))
    else:
        for key in deduction_keys:
            comment = get_comment(key, vary=vary)
            if comment:
                parts.append(comment)

    return " ".join(parts)


# ---------------------------------------------------------------------------
# Rubric Categories
# ---------------------------------------------------------------------------

RUBRIC_CATEGORIES = {
    "whale_sticker": {
        "label": "Whale sticker (pre-lab done before class)",
        "max_deduction": 5,
        "always_on": False,
    },
    "toc": {
        "label": "Table of Contents",
        "max_deduction": 1,
        "always_on": True,
    },
    "lab_title_date": {
        "label": "Lab number, title & date",
        "max_deduction": 5,
        "always_on": True,
    },
    "purpose": {
        "label": "Purpose of experiment",
        "max_deduction": 5,
        "always_on": True,
    },
    "on_time": {
        "label": "On-time submission",
        "max_deduction": 5,
        "always_on": True,
    },
    "complete_doc": {
        "label": "Complete document",
        "max_deduction": 15,
        "always_on": True,
    },
    "materials_methods": {
        "label": "Materials & Methods",
        "max_deduction": 5,
        "always_on": True,
    },
    "results": {
        "label": "Results section",
        "max_deduction": 5,
        "always_on": True,
    },
    "graph_trendline": {
        "label": "Graph / trendline / R\u00b2",
        "max_deduction": 5,
        "always_on": False,
    },
    "graph_axes": {
        "label": "Graph axes labeled",
        "max_deduction": 1,
        "always_on": False,
    },
    "graph_units": {
        "label": "Units on axes",
        "max_deduction": 1,
        "always_on": False,
    },
    "calc_steps": {
        "label": "Calculations: step-by-step work",
        "max_deduction": 2.5,
        "always_on": False,
    },
    "calc_equations": {
        "label": "Calculations: equations written out",
        "max_deduction": 2.5,
        "always_on": False,
    },
    "calc_correct": {
        "label": "Calculations: correct math",
        "max_deduction": 2,
        "always_on": False,
    },
    "calc_values": {
        "label": "Calculations: required values",
        "max_deduction": 2,
        "always_on": False,
    },
    "analysis": {
        "label": "Analysis / Conclusion",
        "max_deduction": 7,
        "always_on": True,
    },
}


def is_criterion_active(category: str, config: CriteriaConfig) -> bool:
    """Check if a rubric category is active given the criteria config."""
    info = RUBRIC_CATEGORIES.get(category)
    if not info:
        return False
    if info["always_on"]:
        return True

    # Map category to config field
    mapping = {
        "whale_sticker": config.whale_stamp,
        "graph_trendline": config.graph_trendline_r2,
        "graph_axes": config.graph_axes_labels,
        "graph_units": config.graph_units_on_axes,
        "calc_steps": config.calculations,
        "calc_equations": config.calculations,
        "calc_correct": config.calculations,
        "calc_values": config.calculations,
    }
    return mapping.get(category, True)


def compute_grade(
    deductions: list[Deduction],
    config: CriteriaConfig,
    student_name: str = "",
    late: bool = False,
) -> GradeResult:
    """
    Compute the final grade from a list of deductions.
    Filters out deductions for disabled criteria.
    """
    max_score = 30.0
    total_deducted = 0.0
    active_deductions = []

    for d in deductions:
        # Check if this deduction's category is active
        if is_criterion_active(d.category, config):
            if d.points < 0:
                # Negative deduction points would inflate the score above max_score.
                # This is a contract violation — skip silently to preserve the invariant
                # that score <= max_score.
                continue
            active_deductions.append(d)
            total_deducted += d.points

    # NOTE: Do NOT auto-apply late deduction here.
    # Canvas (CSUN) applies its own automatic late penalty.
    # Manually deducting -5 causes double-dipping.
    # The late flag is preserved on the GradeResult for informational purposes only.

    score = max(0, max_score - total_deducted)

    # Build breakdown dict
    breakdown = {}
    for cat_key, cat_info in RUBRIC_CATEGORIES.items():
        if not is_criterion_active(cat_key, config):
            breakdown[cat_info["label"]] = "N/A"
            continue
        cat_deductions = [d for d in active_deductions if d.category == cat_key]
        if cat_deductions:
            total = sum(d.points for d in cat_deductions)
            reasons = "; ".join(d.reason for d in cat_deductions)
            breakdown[cat_info["label"]] = f"-{total} ({reasons})"
        else:
            breakdown[cat_info["label"]] = "OK"

    # Assemble comment from deduction keys
    comment_keys = [d.comment_key for d in active_deductions if d.comment_key]
    # Pick opener element based on what's in the submission
    opener = "notes"  # default
    comment = assemble_comment(opener, comment_keys, vary=True)

    return GradeResult(
        student_name=student_name,
        score=score,
        deductions=active_deductions,
        comment=comment,
        breakdown=breakdown,
        late=late,
    )


def apply_override(
    grade: GradeResult,
    override,  # InstructorOverride
) -> GradeResult:
    """Apply an instructor override to a GradeResult.

    - "zero" override: replaces the score with 0 and sets the comment.
    - "deduction" override: subtracts points from the existing score.
    """
    if override.override_type == "zero":
        grade.score = 0
        grade.deductions = [Deduction("complete_doc", 30, override.reason, "ABSENT")]
        grade.comment = get_comment("ABSENT", vary=True)
        grade.breakdown = {"Instructor override": f"0 ({override.reason})"}
    elif override.override_type == "deduction":
        grade.score = max(0, grade.score - override.deduction)
        grade.deductions.append(
            Deduction("complete_doc", override.deduction, override.reason, "INSTRUCTOR_DEDUCTION")
        )
        grade.comment += f" Instructor deduction: -{override.deduction} points."
    return grade


def build_override_result(
    student_name: str,
    override,  # InstructorOverride
) -> GradeResult:
    """Build a GradeResult directly from an instructor override (no Claude needed)."""
    if override.override_type == "zero":
        return GradeResult(
            student_name=student_name,
            score=0,
            deductions=[Deduction("complete_doc", 30, override.reason, "ABSENT")],
            comment=get_comment("ABSENT", vary=True),
            breakdown={"Instructor override": f"0 ({override.reason})"},
        )
    # For deduction-only overrides without a base grade, start from 30
    score = max(0, 30.0 - override.deduction)
    return GradeResult(
        student_name=student_name,
        score=score,
        deductions=[
            Deduction("complete_doc", override.deduction, override.reason, "INSTRUCTOR_DEDUCTION")
        ],
        comment=f"Instructor deduction: -{override.deduction} points.",
        breakdown={"Instructor override": f"-{override.deduction} ({override.reason})"},
    )


def format_grade_output(grade: GradeResult) -> str:
    """Format a GradeResult into the standard text output."""
    lines = []
    lines.append(f"GRADE: {grade.score} / {grade.max_score}")
    lines.append("")
    lines.append("BREAKDOWN:")
    for label, status in grade.breakdown.items():
        lines.append(f"  - {label}: {status}")
    lines.append("")
    lines.append("DEDUCTIONS APPLIED:")
    if grade.deductions:
        for d in grade.deductions:
            lines.append(f"  - {d.category}: -{d.points} ({d.reason})")
    else:
        lines.append("  None")
    lines.append("")
    lines.append("COMMENTS:")
    lines.append(grade.comment)
    if grade.formatting_notes:
        lines.append("")
        lines.append("FORMATTING NOTES:")
        lines.append(grade.formatting_notes)
    return "\n".join(lines)


def get_criteria_menu() -> list[dict]:
    """
    Return the criteria toggle menu for the GUI.
    Each item has: number, label, default_on, deduction_info.
    """
    return [
        {"number": 1, "key": "whale_stamp", "label": "Whale stamp / pre-lab sticker required", "default_on": True, "deduction": "-5 if missing"},
        {"number": 2, "key": "graph_trendline_r2", "label": "Graph with trendline and R\u00b2 required", "default_on": True, "deduction": "-5 if missing"},
        {"number": 3, "key": "graph_axes_labels", "label": "Graph axes labels required", "default_on": True, "deduction": "-1 if missing"},
        {"number": 4, "key": "graph_units_on_axes", "label": "Units on graph axes required", "default_on": True, "deduction": "-1 if missing"},
        {"number": 5, "key": "calculations", "label": "Calculations required", "default_on": True, "deduction": "-2.5 / -2.5 / -2 / -2 if issues"},
        {"number": 6, "key": "data_tables", "label": "Data tables required", "default_on": True, "deduction": "flagged if missing"},
    ]
