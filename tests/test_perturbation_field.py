"""Tests for the perturbation field, the part of the prompt the card is pickiest about.

The card says to describe a genetic perturbation with its knowledge-graph
sentence "rather than the bare gene symbol", and to write a combinatorial
perturbation as each single one in full. Substituting a symbol for a sentence
changes the model's input without changing anything visible in the scored
output, so these are correctness tests, not formatting tests.
"""

from __future__ import annotations

import json
import types

import numpy as np
import pytest

from cgablate.pipeline.perturbation import (
    CANDIDATE_FIELDS,
    GENETIC_FIELD,
    LEGACY_SYMBOL_ALIASES,
    MissingKgSentences,
    canonical_symbol,
    coverage,
    describe_genetic,
    load_kg_sentences,
    with_kg_descriptions,
)

KG = {
    "AHR": "AHR functional AIP\nAHR functional ARNT",
    "FEV": "FEV functional SLC6A4",
    "MIDEAS": "MIDEAS functional SIN3A",
    "TGFBR2": "TGFBR2 functional SMAD3",
}


class TestDescribeGenetic:
    def test_single_uses_the_sentence_not_the_symbol(self):
        out = describe_genetic(["AHR"], KG)
        assert out == f"{GENETIC_FIELD} AHR functional AIP\nAHR functional ARNT"
        # The bare symbol alone must never be the whole description.
        assert out != f"{GENETIC_FIELD} AHR"

    def test_combination_writes_each_perturbation_in_full(self):
        out = describe_genetic(["AHR", "FEV"], KG)
        assert out.count(GENETIC_FIELD) == 2
        assert "AHR functional ARNT" in out and "FEV functional SLC6A4" in out
        # Order follows the caller's, and each entry carries its own label.
        assert out.index("AHR functional AIP") < out.index("FEV functional SLC6A4")

    def test_field_label_is_a_parameter(self):
        out = describe_genetic(["AHR"], KG, field="Gene activation:")
        assert out.startswith("Gene activation: ")
        assert GENETIC_FIELD not in out

    def test_candidate_fields_lead_with_the_documented_label(self):
        # The card documents exactly one genetic label; the alternative exists
        # only to resolve the CRISPRa gap empirically, never as a silent guess.
        assert CANDIDATE_FIELDS[0] == GENETIC_FIELD
        assert len(CANDIDATE_FIELDS) >= 2

    def test_absent_gene_raises_rather_than_falling_back(self):
        with pytest.raises(MissingKgSentences, match="NOSUCHGENE"):
            describe_genetic(["NOSUCHGENE"], KG)


class TestLegacyAliases:
    def test_alias_keys_are_upper_cased(self):
        """The lookup upper-cases the symbol first, so a mixed-case key here
        would never match. It did not, for C3orf72, until this was fixed."""
        assert all(k == k.upper() for k in LEGACY_SYMBOL_ALIASES)

    def test_legacy_symbol_resolves_when_the_new_one_is_present(self):
        assert canonical_symbol("ELMSAN1", KG) == "MIDEAS"
        assert describe_genetic(["ELMSAN1"], KG).endswith("MIDEAS functional SIN3A")

    def test_alias_is_not_applied_when_the_original_is_known(self):
        kg = dict(KG, ELMSAN1="ELMSAN1 functional X")
        assert canonical_symbol("ELMSAN1", kg) == "ELMSAN1"

    def test_alias_is_not_applied_when_the_target_is_also_absent(self):
        kg = {"AHR": KG["AHR"]}
        # MIDEAS is absent too, so nothing is redirected and the gene is
        # reported missing rather than pointed at something that is not there.
        assert canonical_symbol("ELMSAN1", kg) == "ELMSAN1"
        with pytest.raises(MissingKgSentences):
            describe_genetic(["ELMSAN1"], kg)

    def test_unknown_symbol_passes_through_upper_cased(self):
        assert canonical_symbol("tp53", KG) == "TP53"


class TestDatasetRewrite:
    def _dataset(self):
        from cgablate.data import SyntheticSpec, make_dataset

        return make_dataset(SyntheticSpec(name="syn", n_genes=20, n_perturbations=4,
                                          seed=0))

    def test_missing_cases_are_dropped_and_reported_not_described_differently(self):
        ds = self._dataset()
        # None of the synthetic perturbations are in KG.
        new, missing = with_kg_descriptions(ds, KG, skip_missing=True)
        assert len(missing) == len(ds.cases)
        assert new.cases == ()
        assert "dropped for absent kg sentences" in new.notes

    def test_without_skip_the_first_absent_case_raises(self):
        with pytest.raises(MissingKgSentences):
            with_kg_descriptions(self._dataset(), KG, skip_missing=False)

    def test_notes_record_which_field_label_was_used(self):
        ds = self._dataset()
        new, _ = with_kg_descriptions(ds, KG, field="Gene activation:",
                                      skip_missing=True)
        assert "perturbation_field='Gene activation:'" in new.notes

    def test_rewrite_preserves_everything_but_the_description(self):
        from cgablate.types import Dataset, GenePanel, PerturbationCase

        panel = GenePanel(genes=("AHR", "FEV"),
                          baseline_expression=np.array([1.0, 2.0]),
                          detection_rate=np.array([0.5, 0.5]))
        case = PerturbationCase(
            dataset="d", perturbation="AHR+FEV", cell_context="K562", split="test",
            source_ranking=("FEV", "AHR"), mean_shift=None,
            mean_shift_lfc=np.zeros(2), true_lfc=np.ones(2),
            perturbation_description="old", seen_in_training=False,
        )
        ds = Dataset(name="d", panel=panel, cases=(case,), decoder_name="d", assay="a")
        new, missing = with_kg_descriptions(ds, KG)
        assert missing == []
        out = new.cases[0]
        assert out.perturbation == case.perturbation
        assert out.split == case.split
        np.testing.assert_array_equal(out.true_lfc, case.true_lfc)
        assert out.perturbation_description.count(GENETIC_FIELD) == 2


class TestLoading:
    def test_loads_and_upper_cases_keys(self, tmp_path):
        path = tmp_path / "kg.json"
        path.write_text(json.dumps({"ahr": " AHR functional AIP "}))
        kg = load_kg_sentences(path)
        assert kg == {"AHR": "AHR functional AIP"}

    def test_coverage_counts_resolvable_genes(self):
        assert coverage(["AHR", "FEV"], KG) == 1.0
        assert coverage(["AHR", "NOPE"], KG) == 0.5
        assert coverage([], KG) == 0.0


class TestReferenceInferenceDefaults:
    """The backend's defaults ARE the experiment (standing rule 4).

    These need no weights: they read the signature. The backend once defaulted
    to greedy decoding with 512 new tokens, which measures a different system
    from the one whose number is published, so a silent regression here would
    not show up as a failure anywhere else.
    """

    def _defaults(self):
        import inspect

        from cgablate.pipeline.lm import HuggingFaceBackend

        return {
            name: p.default
            for name, p in inspect.signature(HuggingFaceBackend.__init__).parameters.items()
            if p.default is not inspect.Parameter.empty
        }

    def test_defaults_match_the_card(self):
        from cgablate.pipeline.prompt import REFERENCE_SAMPLING

        d = self._defaults()
        assert d["do_sample"] is REFERENCE_SAMPLING["do_sample"] is True
        assert d["temperature"] == REFERENCE_SAMPLING["temperature"] == 0.7
        assert d["max_new_tokens"] == REFERENCE_SAMPLING["max_new_tokens"] == 8192

    def test_turn_format_supplies_bos_exactly_once(self):
        from cgablate.pipeline.prompt import TURN_FORMAT

        wrapped = TURN_FORMAT.format(prompt="X")
        assert wrapped.count("<bos>") == 1
        assert wrapped.startswith("<bos>")
        # The model turn is opened and left open for the continuation.
        assert wrapped.rstrip().endswith("<|turn>model")


class TestStaleGenerationGuard:
    """A cache hit from a different decoding setup must not be served.

    The prompt hash covers the prompt only. A run capped at 256 new tokens and
    one capped at 8192 share it, so without this guard the truncated list is
    returned to the longer run and scored as though complete.
    """

    def _gen(self, revision):
        from cgablate.types import GeneRanking, Generation

        return Generation(
            case_id="c1", prompt_hash="h1",
            ranking=GeneRanking(genes=("A",), signs=(1,)),
            raw_text="+A", model_revision=revision, variant="reference",
        )

    def _backend(self, revision):
        class Stub:
            model_revision = revision

            def generate(self, prompt):
                raise AssertionError("should not regenerate in this test")

        return Stub()

    def test_hit_from_another_setup_raises(self, tmp_path):
        from cgablate.pipeline.cache import GenerationCache
        from cgablate.pipeline.lm import CachingBackend, StaleGeneration
        from cgablate.types import Prompt

        cache = GenerationCache(tmp_path / "c.jsonl")
        cache.put(self._gen("m@main#gen=aaaaaaaaaaaa"))
        cached = CachingBackend(backend=self._backend("m@main#gen=bbbbbbbbbbbb"),
                                cache=cache)
        prompt = Prompt(case_id="c1", text="x", prompt_hash="h1", variant="reference")
        with pytest.raises(StaleGeneration, match="truncated list"):
            cached.generate(prompt)

    def test_hit_from_the_same_setup_is_served(self, tmp_path):
        from cgablate.pipeline.cache import GenerationCache
        from cgablate.pipeline.lm import CachingBackend
        from cgablate.types import Prompt

        cache = GenerationCache(tmp_path / "c.jsonl")
        cache.put(self._gen("m@main#gen=aaaaaaaaaaaa"))
        cached = CachingBackend(backend=self._backend("m@main#gen=aaaaaaaaaaaa"),
                                cache=cache)
        prompt = Prompt(case_id="c1", text="x", prompt_hash="h1", variant="reference")
        assert cached.generate(prompt).raw_text == "+A"


class TestDeviceCacheRelease:
    """A long pass must not grow its footprint past the weights.

    Measured on this project's own run: a 28 GB process footprint against
    15.5 GB of bfloat16 weights on a 36 GB machine, after which three cases
    took 7.4 h, 5.6 h and 4.0 h instead of the measured ~11 min mean, while
    the machine sat on 6.9 GB of swap. The release is dispatched by device so
    it is a no-op where there is no allocator pool to drain.
    """

    def _backend(self, device: str):
        from cgablate.pipeline.lm import HuggingFaceBackend

        backend = object.__new__(HuggingFaceBackend)
        backend.model = types.SimpleNamespace(device=device)
        return backend

    def test_mps_releases_the_pool(self, monkeypatch):
        import torch

        calls = []
        monkeypatch.setattr(torch, "mps",
                            types.SimpleNamespace(empty_cache=lambda: calls.append("mps")),
                            raising=False)
        self._backend("mps:0").release_device_cache()

        assert calls == ["mps"]

    def test_cpu_is_a_no_op(self, monkeypatch):
        import torch

        calls = []
        monkeypatch.setattr(torch, "mps",
                            types.SimpleNamespace(empty_cache=lambda: calls.append("mps")),
                            raising=False)
        self._backend("cpu").release_device_cache()

        assert calls == []

    def test_cuda_releases_the_pool_when_available(self, monkeypatch):
        import torch

        calls = []
        monkeypatch.setattr(torch, "cuda",
                            types.SimpleNamespace(is_available=lambda: True,
                                                  empty_cache=lambda: calls.append("cuda")),
                            raising=False)
        self._backend("cuda:0").release_device_cache()

        assert calls == ["cuda"]
