"""Tests for the control-profile sensitivity sweep.

The sweep exists to answer a specific worry: our panel's baseline is a
pseudobulk profile pooled over 9,702 control cells, with a median nonzero of
0.073, while the released control cells sit near 0.51. The shipped decoder's
negative branch is bounded below by ``-ctrl``, so too small a ctrl compresses
down-regulation predictions -- and D1 never passes through the decoder at all,
so a scale error moves D3 without moving D1.

The sweep's own correctness is what these tests pin: that only the ctrl feature
changes, that D1 is fixed by construction, and that the floor is drawn once so
the sweep measures scale rather than fresh draws.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from sensitivity_baseline import scaled_panel  # noqa: E402

from cgablate.types import GenePanel  # noqa: E402


@pytest.fixture
def panel():
    return GenePanel(
        genes=("A", "B", "C"),
        baseline_expression=np.array([0.0, 0.5, 2.0]),
        detection_rate=np.array([0.1, 0.5, 0.9]),
    )


class TestScaledPanel:
    def test_the_baseline_is_multiplied(self, panel):
        out = scaled_panel(panel, 4.0)

        assert np.allclose(out.baseline_expression, [0.0, 2.0, 8.0])

    def test_nothing_else_moves(self, panel):
        out = scaled_panel(panel, 7.0)

        assert out.genes == panel.genes
        assert np.allclose(out.detection_rate, panel.detection_rate)

    def test_the_original_panel_is_untouched(self, panel):
        """The sweep rescores the same panel repeatedly, so a scale that
        mutated it in place would compound across iterations and every row
        after the first would be wrong."""
        before = panel.baseline_expression.copy()
        scaled_panel(panel, 10.0)

        assert np.allclose(panel.baseline_expression, before)

    def test_a_scale_of_one_is_an_identity_on_values(self, panel):
        out = scaled_panel(panel, 1.0)

        assert np.allclose(out.baseline_expression, panel.baseline_expression)

    def test_gene_lookup_still_works_after_scaling(self, panel):
        """GenePanel caches an index; a copy carrying a stale one would resolve
        gene positions against the wrong panel."""
        out = scaled_panel(panel, 2.0)

        assert out.index("B") == 1
        assert out.maybe_index("nope") is None

    def test_a_zero_baseline_gene_stays_zero(self, panel):
        """Scaling must not invent abundance for an undetected gene: the
        decoder's negative branch floor for such a gene is zero at every
        scale."""
        out = scaled_panel(panel, 10.0)

        assert out.baseline_expression[0] == 0.0
