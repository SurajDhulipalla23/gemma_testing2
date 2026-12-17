"""Tests for merging generation caches.

These exist because of a real error: the overlap between two 20-case samples
was reported as zero when it was three. The check had been done by a throwaway
preview script that sampled from the pre-filter population while the generator
sampled from the post-filter one -- same seed, different population, different
draw. The merge is now the thing that establishes overlap, so it has to key on
the prompt hash, refuse a mix of decoding fingerprints, and say out loud what
it dropped.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from merge_generations import MixedRevisions, merge  # noqa: E402

REV = "model@main#gen=aaaaaaaaaaaa"


def write(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def record(case_id: str, prompt_hash: str, revision: str = REV) -> dict:
    return {"case_id": case_id, "prompt_hash": prompt_hash,
            "model_revision": revision, "raw_text": "MYC up", "tokens": 4,
            "truncated": False, "variant": "reference"}


class TestDeduplication:
    """The error that prompted this file: a shared case counted twice."""

    def test_a_prompt_present_in_both_inputs_is_kept_once(self, tmp_path):
        a = write(tmp_path / "a.jsonl", [record("p/AHR+KLF1", "h1"),
                                         record("p/BAK1+TMSB4X", "h2")])
        b = write(tmp_path / "b.jsonl", [record("p/AHR+KLF1", "h1"),
                                         record("p/CBL+CNN1", "h3")])
        merged, report = merge([a, b], {"h1": "AHR+KLF1", "h2": "BAK1+TMSB4X",
                                        "h3": "CBL+CNN1"})

        assert len(merged) == 3
        assert [r["prompt_hash"] for r in merged] == ["h1", "h2", "h3"]
        assert report["duplicate"] == ["p/AHR+KLF1"]

    def test_the_report_states_the_overlap_rather_than_hiding_it(self, tmp_path):
        """The count that was got wrong must be a reported number, not a side
        effect that a caller has to infer from a length."""
        a = write(tmp_path / "a.jsonl", [record("p/x", "h1"), record("p/y", "h2")])
        b = write(tmp_path / "b.jsonl", [record("p/x", "h1"), record("p/y", "h2")])
        merged, report = merge([a, b], {"h1": "x", "h2": "y"})

        assert len(merged) == 2
        assert sorted(report["duplicate"]) == ["p/x", "p/y"]

    def test_the_first_input_wins_so_inputs_are_in_priority_order(self, tmp_path):
        a = write(tmp_path / "a.jsonl", [record("p/x", "h1") | {"tokens": 111}])
        b = write(tmp_path / "b.jsonl", [record("p/x", "h1") | {"tokens": 222}])
        merged, _ = merge([a, b], {"h1": "x"})

        assert [r["tokens"] for r in merged] == [111]


class TestStalePrompts:
    """A record for a prompt the current build no longer renders is not reusable."""

    def test_a_record_outside_the_current_prompt_set_is_dropped(self, tmp_path):
        a = write(tmp_path / "a.jsonl", [record("p/x", "h1"), record("p/gone", "h9")])
        merged, report = merge([a], {"h1": "x"})

        assert [r["prompt_hash"] for r in merged] == ["h1"]
        assert report["stale"] == ["p/gone"]

    def test_matching_is_by_prompt_hash_not_case_id(self, tmp_path):
        """Same case, re-rendered prompt: the stale generation must not be
        carried forward under its still-valid case id."""
        a = write(tmp_path / "a.jsonl", [record("p/x", "old_hash")])
        merged, report = merge([a], {"new_hash": "x"})

        assert merged == []
        assert report["stale"] == ["p/x"]


class TestRevisionDiscipline:
    """Two decoding fingerprints are two passes, not one cache."""

    def test_a_mix_of_revisions_is_refused(self, tmp_path):
        a = write(tmp_path / "a.jsonl", [record("p/x", "h1")])
        b = write(tmp_path / "b.jsonl",
                  [record("p/y", "h2", revision="model@main#gen=bbbbbbbbbbbb")])

        with pytest.raises(MixedRevisions):
            merge([a, b], {"h1": "x", "h2": "y"})

    def test_a_single_revision_is_recorded_in_the_report(self, tmp_path):
        a = write(tmp_path / "a.jsonl", [record("p/x", "h1")])
        _, report = merge([a], {"h1": "x"})

        assert report["model_revision"] == REV

    def test_an_empty_input_yields_no_revision_rather_than_raising(self, tmp_path):
        a = write(tmp_path / "a.jsonl", [])
        merged, report = merge([a], {"h1": "x"})

        assert merged == []
        assert report["model_revision"] is None


class TestFormat:
    def test_blank_lines_are_tolerated(self, tmp_path):
        path = tmp_path / "a.jsonl"
        path.write_text(json.dumps(record("p/x", "h1")) + "\n\n")
        merged, _ = merge([path], {"h1": "x"})

        assert len(merged) == 1
