"""Tests for per-cell ``Source:`` rankings.

The ``Source:`` field is the largest known difference between this harness's
prompt and the model card's, and the leading suspect for the Phase 0
reproduction gap. These tests pin the three properties the rebuild depends on:
a control cell is a cell whose guide names no gene, the ranking rule is the one
validated against the released sample, and the cell a case draws is the same
one tomorrow as today.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cgablate.data.percell import (TIE_BREAK, choose_cell, control_cell_mask,
                                   render_source)


class TestControlCellMask:
    def test_a_pure_control_guide_is_a_control(self):
        assert control_cell_mask(["NegCtrl10_NegCtrl0"])[0]

    def test_a_half_control_guide_is_not_a_control(self):
        """The property worth a test.

        ``NegCtrl1_FOXA1`` starts with the control prefix but carries a real
        perturbation in its other half. Matching the prefix directly -- the
        obvious implementation -- would pool those cells into the control set
        and quietly contaminate every Source list with perturbed cells.
        """
        assert not control_cell_mask(["NegCtrl1_FOXA1"])[0]

    def test_a_real_double_is_not_a_control(self):
        assert not control_cell_mask(["CEBPE_RUNX1T1"])[0]

    def test_it_returns_one_flag_per_cell_in_order(self):
        m = control_cell_mask(["NegCtrl1_NegCtrl2", "AHR_FEV", "NegCtrl3_NegCtrl4"])
        assert m.tolist() == [True, False, True]


class TestRenderSource:
    def test_it_ranks_by_expression_descending(self):
        out = render_source(np.array([0.5, 3.0, 1.0, 2.0]),
                            ["A", "B", "C", "D"], k=4)
        assert out == ("B", "D", "C", "A")

    def test_ties_keep_panel_order(self):
        """The documented tie-break. Not the release's -- see the module
        docstring -- but deterministic and independent of how the matrix was
        built, which the release's is not."""
        assert TIE_BREAK == "gene_index"
        assert render_source(np.array([1.0, 1.0, 1.0]), ["A", "B", "C"], k=3) \
            == ("A", "B", "C")

    def test_undetected_genes_are_dropped_not_ranked(self):
        """The released sentences contain only detected genes. Padding to k
        with zero-expression genes would put genes the cell does not express
        into the prompt."""
        out = render_source(np.array([0.0, 2.0, 0.0, 1.0]),
                            ["A", "B", "C", "D"], k=4)
        assert out == ("B", "D")

    def test_a_sparse_cell_yields_a_short_list_rather_than_padding(self):
        expr = np.zeros(500)
        expr[:7] = np.arange(7, 0, -1)
        assert len(render_source(expr, [f"G{i}" for i in range(500)], k=1000)) == 7

    def test_k_caps_the_list(self):
        expr = np.arange(100, 0, -1, dtype=float)
        assert len(render_source(expr, [f"G{i}" for i in range(100)], k=10)) == 10

    def test_a_length_mismatch_is_an_error(self):
        with pytest.raises(ValueError, match="entries"):
            render_source(np.array([1.0, 2.0]), ["A", "B", "C"])


class TestChooseCell:
    def test_it_is_in_range(self):
        assert all(0 <= choose_cell(f"case{i}", 50) < 50 for i in range(200))

    def test_different_cases_get_different_cells(self):
        picks = {choose_cell(f"norman/K562/P{i}", 9702) for i in range(100)}
        assert len(picks) > 90, "a keyed draw should rarely collide"

    def test_the_seed_changes_the_draw(self):
        a = choose_cell("norman/K562/AHR+FEV", 9702, seed=0)
        b = choose_cell("norman/K562/AHR+FEV", 9702, seed=1)
        assert a != b

    def test_no_cells_is_an_error_not_a_modulo_by_zero(self):
        with pytest.raises(ValueError, match="no control cells"):
            choose_cell("x", 0)

    def test_it_is_stable_across_processes(self):
        """The load-bearing property, and the reason this uses sha256.

        Python's builtin ``hash()`` is salted per process, so a build run
        tomorrow would assign every case a different control cell and
        invalidate a generation cache that is still perfectly correct -- after
        a pass that costs over a day of GPU time. A single-process test cannot
        catch that, so this one spawns a fresh interpreter.
        """
        here = choose_cell("norman/K562/AHR+FEV", 9702, seed=0)
        code = ("from cgablate.data.percell import choose_cell;"
                "print(choose_cell('norman/K562/AHR+FEV', 9702, seed=0))")
        root = Path(__file__).resolve().parents[1]
        out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                             text=True, cwd=root,
                             env={"PYTHONPATH": str(root / "src"),
                                  "PATH": "/usr/bin:/bin"})
        assert out.returncode == 0, out.stderr
        assert int(out.stdout.strip()) == here


class TestTheReleasedRuleIsNotClaimedToBeMatched:
    def test_the_module_documents_that_ties_are_unrecoverable(self):
        """If this warning is ever dropped, the next reader will take the
        per-cell lists for byte-faithful copies of the card's."""
        import cgablate.data.percell as m
        doc = m.__doc__.lower()
        assert "not recoverable" in doc or "not reproducible" in doc
        assert "0.529" in m.__doc__, "the cell-to-cell scale must stay quoted"
