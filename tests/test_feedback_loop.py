"""Tests for notebook_grader.feedback_loop (S4 grader-side).

Coverage maps onto the S4-SPEC falsifiable criteria:
* #3  -- low-confidence detection populates the review queue
* #4  -- corrections persist to the engine DB via record_correction
* #5  -- repeated sessions for the same student accumulate per writer
* #7  -- LABGRADER_REVIEW_CORRECTIONS off is a structural no-op
"""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest

# notebook_grader/__init__.py eagerly imports pipeline.py, which transitively
# requires the exam-grader package (a runtime sibling-repo dep). The S4
# feedback_loop module is intentionally standalone, so load it by file path
# to keep these tests independent of the rest of the package's install state.
_FEEDBACK_LOOP_PATH = (
    Path(__file__).resolve().parent.parent
    / "notebook_grader"
    / "feedback_loop.py"
)
_spec = importlib.util.spec_from_file_location(
    "notebook_grader_feedback_loop", _FEEDBACK_LOOP_PATH
)
feedback_loop = importlib.util.module_from_spec(_spec)
sys.modules["notebook_grader_feedback_loop"] = feedback_loop
_spec.loader.exec_module(feedback_loop)

DEFAULT_THRESHOLD = feedback_loop.DEFAULT_THRESHOLD
REVIEW_ENABLED_ENV = feedback_loop.REVIEW_ENABLED_ENV
REVIEW_THRESHOLD_ENV = feedback_loop.REVIEW_THRESHOLD_ENV
ReviewTarget = feedback_loop.ReviewTarget
extract_alt_markers = feedback_loop.extract_alt_markers
extract_review_targets = feedback_loop.extract_review_targets
is_review_enabled = feedback_loop.is_review_enabled
make_writer_id = feedback_loop.make_writer_id
record_corrections = feedback_loop.record_corrections
run_review_session = feedback_loop.run_review_session
prompt_corrections_cli = feedback_loop.prompt_corrections_cli


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@dataclass
class FakeConsensus:
    """Stand-in for handwriting_engine.providers.base.ConsensusResult."""

    text: str = ""
    confidence: float = 1.0
    confidence_level: str = "HIGH"
    disagreements: list[str] = field(default_factory=list)


def _png_bytes() -> bytes:
    # Minimal 1x1 PNG (transparent).
    return (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\xfa\xcf"
        b"\x00\x00\x00\x03\x00\x01\x16\xfb\x96\xea\x00\x00\x00\x00IEND\xaeB`\x82"
    )


@pytest.fixture
def png_path(tmp_path):
    p = tmp_path / "page.png"
    p.write_bytes(_png_bytes())
    return str(p)


@pytest.fixture
def png_path_2(tmp_path):
    # Different bytes -> different sha256 -> separate sample row in the DB.
    p = tmp_path / "page2.png"
    p.write_bytes(_png_bytes() + b"\x00")
    return str(p)


@pytest.fixture
def engine_conn():
    """In-memory engine benchmark DB with the v5 schema applied."""
    from handwriting_engine.benchmark.db import get_connection

    conn = get_connection(":memory:")
    yield conn
    conn.close()


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


class TestAltMarkers:
    def test_empty_text_returns_empty_list(self):
        assert extract_alt_markers("") == []

    def test_pulls_alternatives(self):
        markers = extract_alt_markers("the [?alt: cat/cot] sat")
        assert len(markers) == 1
        assert markers[0]["alternatives"] == ["cat", "cot"]
        assert markers[0]["raw"] == "[?alt: cat/cot]"

    def test_multiple_markers(self):
        text = "[?alt: a/b] and [?alt: c/d/e]"
        markers = extract_alt_markers(text)
        assert [m["alternatives"] for m in markers] == [["a", "b"], ["c", "d", "e"]]


class TestMakeWriterId:
    def test_simple(self):
        assert make_writer_id(course="bio101", student_id="jdoe") == "prof-bio101-jdoe"

    def test_slugifies_whitespace_and_case(self):
        wid = make_writer_id(course="BIO 101", student_id="Jane Doe")
        assert wid == "prof-bio-101-jane-doe"

    def test_collapses_punctuation(self):
        assert (
            make_writer_id(course="CHEM/210L", student_id="A. Smith")
            == "prof-chem-210l-a-smith"
        )

    def test_rejects_empty_inputs(self):
        with pytest.raises(ValueError):
            make_writer_id(course="", student_id="x")
        with pytest.raises(ValueError):
            make_writer_id(course="x", student_id="")

    def test_rejects_inputs_that_slug_to_empty(self):
        with pytest.raises(ValueError):
            make_writer_id(course="!!!", student_id="abc")


class TestEnvHelpers:
    def test_disabled_by_default(self):
        assert is_review_enabled({}) is False

    def test_enabled_for_truthy_values(self):
        for val in ("1", "true", "TRUE", "yes", "on"):
            assert is_review_enabled({REVIEW_ENABLED_ENV: val}) is True

    def test_disabled_for_other_values(self):
        for val in ("0", "false", "no", "", "  "):
            assert is_review_enabled({REVIEW_ENABLED_ENV: val}) is False


# ---------------------------------------------------------------------------
# Criterion #3 -- low-confidence detection
# ---------------------------------------------------------------------------


class TestExtractReviewTargets:
    def test_high_confidence_clean_text_yields_no_targets(self, png_path):
        consensus = FakeConsensus(text="all clear", confidence=0.95, confidence_level="HIGH")
        assert extract_review_targets(consensus, image_path=png_path) == []

    def test_low_confidence_below_threshold_triggers_review(self, png_path):
        consensus = FakeConsensus(
            text="muddy reading", confidence=0.55, confidence_level="HIGH"
        )
        targets = extract_review_targets(consensus, image_path=png_path)
        assert len(targets) == 1
        assert targets[0].original_text == "muddy reading"
        assert targets[0].confidence == pytest.approx(0.55)

    def test_low_confidence_level_triggers_review_even_at_high_score(self, png_path):
        consensus = FakeConsensus(text="x", confidence=0.99, confidence_level="LOW")
        assert len(extract_review_targets(consensus, image_path=png_path)) == 1

    def test_alt_markers_trigger_review(self, png_path):
        consensus = FakeConsensus(
            text="the [?alt: cat/cot] sat", confidence=0.95, confidence_level="HIGH"
        )
        targets = extract_review_targets(consensus, image_path=png_path)
        assert len(targets) == 1
        assert targets[0].alt_markers[0]["alternatives"] == ["cat", "cot"]

    def test_provider_disagreements_trigger_review(self, png_path):
        consensus = FakeConsensus(
            text="ambiguous",
            confidence=0.95,
            confidence_level="HIGH",
            disagreements=["claude:foo|gemini:bar"],
        )
        assert len(extract_review_targets(consensus, image_path=png_path)) == 1

    def test_threshold_is_honored(self, png_path):
        consensus = FakeConsensus(text="x", confidence=0.65, confidence_level="HIGH")
        # Default 0.7 -> below threshold -> trigger.
        assert len(extract_review_targets(consensus, image_path=png_path)) == 1
        # Lower threshold to 0.6 -> 0.65 is now above -> no trigger.
        assert extract_review_targets(consensus, image_path=png_path, threshold=0.6) == []

    def test_none_consensus_yields_no_targets(self, png_path):
        assert extract_review_targets(None, image_path=png_path) == []

    def test_region_label_defaults_to_basename(self, png_path):
        consensus = FakeConsensus(text="x", confidence=0.1, confidence_level="LOW")
        targets = extract_review_targets(consensus, image_path=png_path)
        assert targets[0].region_label == os.path.basename(png_path)


# ---------------------------------------------------------------------------
# Criterion #4 -- corrections persist to the engine DB
# ---------------------------------------------------------------------------


class TestRecordCorrections:
    def test_writes_one_row_per_correction(self, png_path, engine_conn):
        targets = [
            ReviewTarget(
                image_path=png_path,
                original_text="thier",
                confidence=0.4,
                corrected_text="their",
            ),
            ReviewTarget(
                image_path=png_path,
                original_text="recieve",
                confidence=0.5,
                corrected_text="receive",
            ),
        ]
        written = record_corrections(targets, writer_id="prof-x-y", conn=engine_conn)
        assert written == 2
        count = engine_conn.execute("SELECT COUNT(*) FROM corrections").fetchone()[0]
        assert count == 2

    def test_skips_targets_with_no_response(self, png_path, engine_conn):
        targets = [
            ReviewTarget(image_path=png_path, original_text="x", confidence=0.1),
            ReviewTarget(
                image_path=png_path,
                original_text="x",
                confidence=0.1,
                corrected_text="X",
            ),
        ]
        assert record_corrections(targets, writer_id="prof-a-b", conn=engine_conn) == 1

    def test_accepted_target_records_engine_text_as_ground_truth(
        self, png_path, engine_conn
    ):
        targets = [
            ReviewTarget(
                image_path=png_path,
                original_text="cat",
                confidence=0.6,
                accepted=True,
            )
        ]
        record_corrections(targets, writer_id="prof-c-d", conn=engine_conn)
        row = engine_conn.execute(
            "SELECT original_text, source FROM corrections"
        ).fetchone()
        assert row["original_text"] == "cat"
        gt = engine_conn.execute(
            "SELECT text FROM ground_truths"
        ).fetchone()
        assert gt["text"] == "cat"

    def test_correction_links_to_writer_id_in_samples(self, png_path, engine_conn):
        targets = [
            ReviewTarget(
                image_path=png_path,
                original_text="O",
                confidence=0.3,
                corrected_text="0",
            )
        ]
        record_corrections(targets, writer_id="prof-bio101-jdoe", conn=engine_conn)
        row = engine_conn.execute("SELECT student FROM samples").fetchone()
        assert row["student"] == "prof-bio101-jdoe"


# ---------------------------------------------------------------------------
# Criterion #5 -- per-writer accumulation across sessions
# ---------------------------------------------------------------------------


class TestPerWriterAccumulation:
    def test_two_sessions_same_writer_grow_counts_for_that_writer(
        self, png_path, png_path_2, engine_conn
    ):
        writer = "prof-bio101-jdoe"
        # Session 1: one correction on page.png.
        record_corrections(
            [
                ReviewTarget(
                    image_path=png_path,
                    original_text="thier",
                    confidence=0.4,
                    corrected_text="their",
                )
            ],
            writer_id=writer,
            conn=engine_conn,
        )
        # Session 2: another correction on a different image, same writer.
        record_corrections(
            [
                ReviewTarget(
                    image_path=png_path_2,
                    original_text="recieve",
                    confidence=0.5,
                    corrected_text="receive",
                )
            ],
            writer_id=writer,
            conn=engine_conn,
        )

        sample_count = engine_conn.execute(
            "SELECT COUNT(*) FROM samples WHERE student = ?", (writer,)
        ).fetchone()[0]
        assert sample_count == 2

        correction_count = engine_conn.execute(
            "SELECT COUNT(*) FROM corrections"
        ).fetchone()[0]
        assert correction_count == 2

    def test_repeated_correction_on_same_image_dedupes_sample(
        self, png_path, engine_conn
    ):
        # SPEC #1 contract: same image_hash -> one sample row, but each call
        # records a fresh correction row.
        target = ReviewTarget(
            image_path=png_path,
            original_text="thier",
            confidence=0.4,
            corrected_text="their",
        )
        record_corrections([target], writer_id="prof-x-y", conn=engine_conn)
        record_corrections([target], writer_id="prof-x-y", conn=engine_conn)

        samples = engine_conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
        gts = engine_conn.execute("SELECT COUNT(*) FROM ground_truths").fetchone()[0]
        corrections = engine_conn.execute(
            "SELECT COUNT(*) FROM corrections"
        ).fetchone()[0]
        assert samples == 1
        assert gts == 1
        assert corrections == 2


# ---------------------------------------------------------------------------
# Criterion #7 -- opt-in: disabled flag is a structural no-op
# ---------------------------------------------------------------------------


class TestRunReviewSessionOptIn:
    def test_disabled_env_returns_zero_without_calling_reader(
        self, png_path, engine_conn
    ):
        calls = {"reader": 0, "prompter": 0}

        def reader(_path):
            calls["reader"] += 1
            return FakeConsensus(text="x", confidence=0.1)

        def prompter(targets):
            calls["prompter"] += 1
            return targets

        # Empty env -> review disabled.
        written = run_review_session(
            image_path=png_path,
            course="bio101",
            student_id="jdoe",
            reader=reader,
            prompter=prompter,
            conn=engine_conn,
            env={},
        )
        assert written == 0
        assert calls == {"reader": 0, "prompter": 0}
        # And nothing was persisted.
        count = engine_conn.execute("SELECT COUNT(*) FROM corrections").fetchone()[0]
        assert count == 0

    def test_enabled_env_runs_full_pipeline(self, png_path, engine_conn):
        consensus = FakeConsensus(
            text="thier", confidence=0.4, confidence_level="LOW"
        )

        def reader(_path):
            return consensus

        def prompter(targets):
            for t in targets:
                t.corrected_text = "their"
            return targets

        written = run_review_session(
            image_path=png_path,
            course="bio101",
            student_id="jdoe",
            reader=reader,
            prompter=prompter,
            conn=engine_conn,
            env={REVIEW_ENABLED_ENV: "1"},
        )
        assert written == 1

        row = engine_conn.execute(
            "SELECT student FROM samples"
        ).fetchone()
        assert row["student"] == "prof-bio101-jdoe"

        correction = engine_conn.execute(
            "SELECT original_text, confidence, source FROM corrections"
        ).fetchone()
        assert correction["original_text"] == "thier"
        assert correction["confidence"] == pytest.approx(0.4)
        assert correction["source"] == "labgrader"

    def test_high_confidence_read_records_nothing(self, png_path, engine_conn):
        consensus = FakeConsensus(
            text="all clear", confidence=0.95, confidence_level="HIGH"
        )

        def reader(_path):
            return consensus

        def prompter(_targets):  # pragma: no cover - shouldn't be called
            raise AssertionError("prompter must not be called when no targets")

        written = run_review_session(
            image_path=png_path,
            course="bio101",
            student_id="jdoe",
            reader=reader,
            prompter=prompter,
            conn=engine_conn,
            env={REVIEW_ENABLED_ENV: "1"},
        )
        assert written == 0

    def test_threshold_env_overrides_default(self, png_path, engine_conn):
        # Confidence 0.65 is below the default 0.7 threshold, but above 0.5.
        consensus = FakeConsensus(text="ok", confidence=0.65, confidence_level="HIGH")

        def reader(_path):
            return consensus

        def prompter(targets):  # pragma: no cover
            raise AssertionError("prompter must not be called when threshold filters")

        written = run_review_session(
            image_path=png_path,
            course="bio101",
            student_id="jdoe",
            reader=reader,
            prompter=prompter,
            conn=engine_conn,
            env={REVIEW_ENABLED_ENV: "1", REVIEW_THRESHOLD_ENV: "0.5"},
        )
        assert written == 0


# ---------------------------------------------------------------------------
# CLI prompt loop (the v0 capture UX)
# ---------------------------------------------------------------------------


class TestPromptCorrectionsCLI:
    def _target(self):
        return ReviewTarget(
            image_path="/tmp/page.png",
            original_text="thier",
            confidence=0.4,
            confidence_level="LOW",
        )

    def test_blank_input_accepts_engine_text(self):
        target = self._target()
        result = prompt_corrections_cli(
            [target], input_fn=lambda _p: "", print_fn=lambda *a, **k: None
        )
        assert result[0].accepted is True
        assert result[0].text_to_record == "thier"

    def test_correction_overrides_engine_text(self):
        target = self._target()
        result = prompt_corrections_cli(
            [target], input_fn=lambda _p: "their", print_fn=lambda *a, **k: None
        )
        assert result[0].corrected_text == "their"
        assert result[0].accepted is False
        assert result[0].text_to_record == "their"

    def test_skip_leaves_no_response(self):
        target = self._target()
        prompt_corrections_cli(
            [target], input_fn=lambda _p: "skip", print_fn=lambda *a, **k: None
        )
        assert target.has_response is False
        assert target.text_to_record is None

    def test_quit_short_circuits_remaining_targets(self):
        targets = [self._target(), self._target()]
        responses = iter(["q", "should-not-be-asked"])
        prompt_corrections_cli(
            targets,
            input_fn=lambda _p: next(responses),
            print_fn=lambda *a, **k: None,
        )
        assert targets[0].has_response is False
        assert targets[1].has_response is False


# ---------------------------------------------------------------------------
# Default threshold sanity check (S4-SPEC criterion #3 names 0.7 explicitly)
# ---------------------------------------------------------------------------


def test_default_threshold_matches_spec():
    assert DEFAULT_THRESHOLD == 0.7
