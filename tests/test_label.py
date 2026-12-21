"""Tests for the perturbation-field-label probe.

The probe exists because Norman is CRISPR activation while the model card
documents only ``Gene knockdown:``. Its conclusions rest on two structural
claims, and the tests that matter most here are the ones that would catch those
claims being wrong rather than merely unproven:

* a knowledge-graph entry carrying a direction word must be *found*, so the
  "none of 19,881 mention direction" result is a measurement and not a broken
  matcher;
* a gene the model never named must never be counted as a gene the model called
  down, because those are different answers and averaging them would hide the
  second.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from cgablate.eval.label import (DIRECTION_WORDS, directional_entries,
                                 perturbed_genes, probe, ranking_overlap,
                                 summarise)
from cgablate.pipeline.cache import GenerationCache
from cgablate.pipeline.perturbation import (CANDIDATE_FIELDS, GENETIC_FIELD,
                                            LABEL_IMPLIES_UP,
                                            with_kg_descriptions)
from cgablate.pipeline.prompt import render
from cgablate.types import GenePanel, GeneRanking, Generation, PerturbationCase


def _panel(genes):
    n = len(genes)
    return GenePanel(
        genes=tuple(genes),
        baseline_expression=np.linspace(1.0, 2.0, n),
        detection_rate=np.full(n, 0.5),
    )


def _case(perturbation, panel, lfc):
    return PerturbationCase(
        dataset="t",
        perturbation=perturbation,
        cell_context="K562",
        split="test",
        source_ranking=tuple(panel.genes),
        mean_shift=GeneRanking(genes=(), signs=()),
        mean_shift_lfc=np.zeros(panel.n_genes),
        true_lfc=np.asarray(lfc, dtype=float),
    )


class TestDirectionalEntries:
    """The matcher has to be able to find direction words at all."""

    def test_it_finds_an_entry_that_states_a_direction(self):
        kg = {"A": "A is knocked down in this screen", "B": "B functional C"}
        assert directional_entries(kg) == ["A"]

    def test_it_matches_word_stems_not_just_exact_words(self):
        # "activat" has to catch activation/activated/activating, or the
        # released sentences could carry direction and be reported as clean.
        for text in ("gene activation", "activated by X", "activating signal"):
            assert directional_entries({"G": text}) == ["G"]

    def test_it_is_case_insensitive(self):
        assert directional_entries({"G": "CRISPRa screen"}) == ["G"]

    def test_an_edge_list_entry_carries_no_direction(self):
        # This is the released format: `GENE functional PARTNER` lines.
        kg = {"AHR": "AHR functional AIP\nAHR functional ARNT\nAIP functional ARNT"}
        assert directional_entries(kg) == []

    def test_every_direction_word_is_matchable(self):
        for word in DIRECTION_WORDS:
            assert directional_entries({"G": f"prefix {word} suffix"}) == ["G"]


class TestPerturbedGenes:
    def test_a_single_perturbation(self):
        panel = _panel(["A", "B"])
        assert perturbed_genes(_case("A", panel, [1.0, 0.0])) == ("A",)

    def test_a_double_perturbation_splits_on_plus(self):
        panel = _panel(["A", "B"])
        assert perturbed_genes(_case("A+B", panel, [1.0, 1.0])) == ("A", "B")


class TestProbe:
    def test_a_named_gene_records_its_sign_and_position(self):
        panel = _panel(["A", "B", "C"])
        case = _case("B", panel, [0.0, 0.7, 0.0])
        ranking = GeneRanking(genes=("A", "B"), signs=(-1, 1))
        slot, = probe([case], [ranking], panel)["slots"]
        assert slot["state"] == "named"
        assert slot["model_sign"] == 1
        assert slot["position"] == 1
        assert slot["true_lfc"] == pytest.approx(0.7)

    def test_a_gene_the_model_never_named_is_absent_not_down(self):
        """The distinction the whole probe turns on."""
        panel = _panel(["A", "B", "C"])
        case = _case("C", panel, [0.0, 0.0, 0.9])
        ranking = GeneRanking(genes=("A", "B"), signs=(1, -1))
        slot, = probe([case], [ranking], panel)["slots"]
        assert slot["state"] == "absent"
        assert slot["model_sign"] is None

    def test_a_gene_outside_the_panel_is_kept_apart(self):
        panel = _panel(["A", "B"])
        case = _case("Z", panel, [0.0, 0.0])
        slot, = probe([case], [GeneRanking(genes=("A",), signs=(1,))], panel)["slots"]
        assert slot["state"] == "not_in_panel"
        assert "true_lfc" not in slot

    def test_a_double_yields_one_slot_per_gene(self):
        panel = _panel(["A", "B", "C"])
        case = _case("A+C", panel, [0.5, 0.0, 0.5])
        slots = probe([case], [GeneRanking(genes=("A",), signs=(1,))], panel)["slots"]
        assert [s["gene"] for s in slots] == ["A", "C"]
        assert [s["state"] for s in slots] == ["named", "absent"]


class TestSummarise:
    def test_absent_genes_are_excluded_from_the_sign_statistics(self):
        """An absent gene must not dilute or inflate the up fraction."""
        slots = [
            {"state": "named", "model_sign": 1, "position": 0, "true_lfc": 1.0},
            {"state": "absent", "model_sign": None, "position": None,
             "true_lfc": 1.0},
        ]
        s = summarise(slots)
        assert s["in_panel"] == 2 and s["named"] == 1
        assert s["model_up_fraction"] == 1.0  # not 0.5
        assert s["named_fraction"] == pytest.approx(0.5)

    def test_truth_statistics_use_every_in_panel_slot(self):
        slots = [
            {"state": "named", "model_sign": -1, "position": 3, "true_lfc": 2.0},
            {"state": "absent", "model_sign": None, "position": None,
             "true_lfc": 4.0},
            {"state": "not_in_panel"},
        ]
        s = summarise(slots)
        assert s["truth_up_fraction"] == 1.0
        assert s["truth_median_lfc"] == pytest.approx(3.0)
        assert s["slots"] == 3 and s["in_panel"] == 2

    def test_sign_agreement_compares_against_truth(self):
        slots = [
            {"state": "named", "model_sign": 1, "position": 0, "true_lfc": 1.0},
            {"state": "named", "model_sign": -1, "position": 1, "true_lfc": 1.0},
        ]
        assert summarise(slots)["sign_agreement"] == pytest.approx(0.5)

    def test_no_named_slots_leaves_the_model_keys_out(self):
        s = summarise([{"state": "absent", "model_sign": None, "position": None,
                        "true_lfc": 1.0}])
        assert "model_up_fraction" not in s
        assert s["named"] == 0

    def test_no_in_panel_slots_does_not_divide_by_zero(self):
        s = summarise([{"state": "not_in_panel"}])
        assert np.isnan(s["named_fraction"])
        assert np.isnan(s["truth_up_fraction"])


class TestRankingOverlap:
    def test_identical_rankings_agree_completely(self):
        r = GeneRanking(genes=("A", "B"), signs=(1, -1))
        o = ranking_overlap(r, r)
        assert o["jaccard"] == 1.0 and o["sign_agreement"] == 1.0

    def test_sign_agreement_is_computed_on_shared_genes_only(self):
        """A gene only one label named has no sign to compare."""
        a = GeneRanking(genes=("A", "B"), signs=(1, 1))
        b = GeneRanking(genes=("B", "C"), signs=(1, -1))
        o = ranking_overlap(a, b)
        assert o["shared"] == 1
        assert o["jaccard"] == pytest.approx(1 / 3)
        assert o["sign_agreement"] == 1.0  # B agrees; A and C are not compared

    def test_disjoint_rankings_report_undefined_sign_agreement(self):
        a = GeneRanking(genes=("A",), signs=(1,))
        b = GeneRanking(genes=("B",), signs=(1,))
        o = ranking_overlap(a, b)
        assert o["jaccard"] == 0.0
        assert np.isnan(o["sign_agreement"])


class TestLabelIsPartOfThePromptHash:
    """Scoring a cache under the wrong label must match nothing.

    This is the property that keeps the two passes from being silently mixed.
    A generation made under ``Gene activation:`` is a generation from a
    different prompt, so matching it to a knockdown-labelled prompt would
    compare two inputs as though they were one.
    """

    def test_the_two_labels_give_different_prompt_hashes(self, small_dataset):
        kg = {g.upper(): f"{g} functional X" for g in small_dataset.panel.genes}
        kg.update({p.split("+")[0].upper(): "x functional y"
                   for p in (c.perturbation for c in small_dataset.cases)})
        hashes = []
        for field in CANDIDATE_FIELDS:
            ds, _ = with_kg_descriptions(small_dataset, kg, field=field,
                                         skip_missing=True)
            assert ds.cases, "fixture must describe at least one case"
            hashes.append(render(ds.cases[0], ds, warn_unverified=False).prompt_hash)
        assert hashes[0] != hashes[1]

    def test_a_cache_from_one_label_is_invisible_to_the_other(
        self, small_dataset, tmp_path
    ):
        kg = {g.upper(): f"{g} functional X" for g in small_dataset.panel.genes}
        kg.update({p.split("+")[0].upper(): "x functional y"
                   for p in (c.perturbation for c in small_dataset.cases)})
        ds_kd, _ = with_kg_descriptions(small_dataset, kg, field=GENETIC_FIELD,
                                        skip_missing=True)
        ds_act, _ = with_kg_descriptions(small_dataset, kg,
                                         field="Gene activation:",
                                         skip_missing=True)
        case = ds_kd.cases[0]
        cache = GenerationCache(tmp_path / "kd.jsonl")
        cache.put(Generation(
            case_id=case.case_id,
            prompt_hash=render(case, ds_kd, warn_unverified=False).prompt_hash,
            ranking=GeneRanking(genes=(ds_kd.panel.genes[0],), signs=(1,)),
        ))
        other = render(ds_act.cases[0], ds_act, warn_unverified=False)
        assert cache.get(other.prompt_hash) is None

    def test_the_label_reaches_the_rendered_prompt_text(self, small_dataset):
        kg = {g.upper(): f"{g} functional X" for g in small_dataset.panel.genes}
        kg.update({p.split("+")[0].upper(): "x functional y"
                   for p in (c.perturbation for c in small_dataset.cases)})
        ds, _ = with_kg_descriptions(small_dataset, kg,
                                     field="Gene activation:",
                                     skip_missing=True)
        text = render(ds.cases[0], ds, warn_unverified=False).text
        assert "Gene activation:" in text
        assert "Gene knockdown:" not in text


class TestLabelImpliesUp:
    """The map that keeps a probe's up fraction from being read backwards."""

    def test_it_covers_every_candidate_field(self):
        """A label with no entry would raise KeyError mid-probe."""
        assert set(LABEL_IMPLIES_UP) == set(CANDIDATE_FIELDS)

    def test_the_documented_label_implies_down(self):
        assert LABEL_IMPLIES_UP[GENETIC_FIELD] is False

    def test_the_activation_label_implies_up(self):
        assert LABEL_IMPLIES_UP["Gene activation:"] is True

    def test_the_same_up_fraction_means_opposite_things(self):
        """Why the map exists at all.

        95% up is the model *defying* a knockdown label and *agreeing*
        with an activation one. Reading the number without the frame
        reported the activation pass as evidence the label is ignored,
        which is the opposite of what it shows.
        """
        up_fraction = 0.95
        agrees = {f: (up_fraction if implies_up else 1.0 - up_fraction)
                  for f, implies_up in LABEL_IMPLIES_UP.items()}
        assert agrees[GENETIC_FIELD] < 0.1
        assert agrees["Gene activation:"] > 0.9
