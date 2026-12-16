"""Core data model, parsing, prompt rendering and the generation cache."""

from __future__ import annotations

import numpy as np
import pytest

from cgablate.pipeline import (
    CacheMiss,
    GenerationCache,
    PromptTemplate,
    ReplayBackend,
    parse_ranking,
    render,
    render_all,
)
from cgablate.pipeline.prompt import VARIANTS
from cgablate.types import GeneRanking, Generation, Prompt


class TestGeneRanking:
    def test_rejects_unsigned_tokens(self):
        # A guessed sign would silently corrupt D4/D5/D9, which are defined
        # entirely by the sign partition.
        with pytest.raises(ValueError, match="unsigned token"):
            GeneRanking.from_tokens(["+A", "B"])

    def test_rejects_duplicate_genes(self):
        with pytest.raises(ValueError, match="duplicate genes"):
            GeneRanking(genes=("A", "A"), signs=(1, -1))

    def test_rejects_length_mismatch(self):
        with pytest.raises(ValueError, match="length mismatch"):
            GeneRanking(genes=("A", "B"), signs=(1,))

    def test_sign_counts_and_views(self):
        r = GeneRanking.from_tokens(["+A", "-B", "+C"])
        assert r.sign_counts == (2, 1)
        assert r.up() == ("A", "C")
        assert r.down() == ("B",)
        assert r.tokens == ("+A", "-B", "+C")

    def test_truncate_preserves_order(self):
        r = GeneRanking.from_tokens(["+A", "-B", "+C", "-D"])
        assert r.truncate(2).tokens == ("+A", "-B")

    def test_from_lfc_orders_by_absolute_effect(self, small_dataset):
        panel = small_dataset.panel
        lfc = np.zeros(panel.n_genes)
        lfc[5] = -3.0
        lfc[9] = 1.0
        lfc[2] = 2.0
        r = GeneRanking.from_lfc(lfc, panel, k=3)
        assert r.genes == (panel.genes[5], panel.genes[2], panel.genes[9])
        assert r.signs == (-1, 1, 1)

    def test_restrict_to_drops_off_panel(self):
        r = GeneRanking.from_tokens(["+A", "-B", "+C"])
        assert r.restrict_to({"A", "C"}).tokens == ("+A", "+C")


class TestPerturbationCase:
    def test_true_residual_removes_supplied_baseline(self, small_dataset):
        case = small_dataset.cases[0]
        np.testing.assert_allclose(
            case.true_residual(), case.true_lfc - case.mean_shift_lfc
        )

    def test_case_id_is_unique_per_dataset(self, residual_dominant):
        ids = [c.case_id for c in residual_dominant.cases]
        assert len(ids) == len(set(ids))

    def test_dataset_rejects_foreign_cases(self, small_dataset, residual_dominant):
        from cgablate.types import Dataset

        with pytest.raises(ValueError, match="another dataset"):
            Dataset(
                name="other",
                panel=small_dataset.panel,
                cases=small_dataset.cases,
                decoder_name="x",
                assay="y",
            )


class TestParsing:
    def test_extracts_tokens_from_prose(self):
        r, rep = parse_ranking("Here you go: +TP53, -MYC and +EGFR.")
        assert r.tokens == ("+TP53", "-MYC", "+EGFR")
        assert rep.n_kept == 3

    def test_first_occurrence_wins_on_repeats(self):
        r, rep = parse_ranking("+A -B +A -A")
        assert r.tokens == ("+A", "-B")
        assert rep.n_duplicates == 2

    def test_off_panel_genes_are_counted_not_silently_dropped(self, small_dataset):
        panel = small_dataset.panel
        text = f"+{panel.genes[0]} +NOTAGENE -{panel.genes[1]}"
        r, rep = parse_ranking(text, panel=panel)
        assert len(r) == 2
        assert rep.n_off_panel == 1
        assert rep.off_panel_examples == ["NOTAGENE"]
        assert rep.off_panel_fraction == pytest.approx(1 / 3)

    def test_max_length_truncates(self):
        r, _ = parse_ranking("+A +B +C +D", max_length=2)
        assert len(r) == 2

    def test_empty_output_reports_not_ok(self):
        r, rep = parse_ranking("I cannot answer that.")
        assert len(r) == 0
        assert not rep.ok


def _has_section(text: str, label: str) -> bool:
    """True when ``label`` begins a line, i.e. appears as a prompt field rather
    than as a mention inside the preamble's prose."""
    return any(line.startswith(label) for line in text.split("\n"))


class TestPromptRendering:
    def test_reference_prompt_has_both_data_fields(self, small_dataset):
        case = small_dataset.cases[0]
        p = render(case, small_dataset, warn_unverified=False)
        assert "Source:" in p.text
        assert "Mean Global prediction:" in p.text

    def test_unverified_template_warns(self, small_dataset):
        # Standing rule 4 / Phase 0: an unverified template must never be used
        # silently, since a template mismatch invalidates every arm at once.
        case = small_dataset.cases[0]
        unverified = PromptTemplate(
            template_id="hand-rolled", verified_against_reference=False
        )
        with pytest.warns(UserWarning, match="not verified"):
            render(case, small_dataset, unverified, warn_unverified=True)

    def test_verified_template_does_not_warn(self, small_dataset, recwarn):
        case = small_dataset.cases[0]
        template = PromptTemplate(verified_against_reference=True)
        render(case, small_dataset, template, warn_unverified=True)
        assert not [w for w in recwarn if "not verified" in str(w.message)]

    def test_p1_removes_only_the_baseline_field(self, small_dataset):
        case = small_dataset.cases[0]
        ref = render(case, small_dataset, variant="reference", warn_unverified=False)
        p1 = render(case, small_dataset, variant="P1", warn_unverified=False)
        # The verified preamble *mentions* both labels in its instruction
        # text, so presence is tested on the labelled SECTION, not on the
        # substring. See test_p1_leaves_the_preamble_referring_to_a_dropped_field.
        assert not _has_section(p1.text, "Mean Global prediction:")
        assert _has_section(p1.text, "Source:")
        # The Source field itself is byte-identical: only one field changed.
        src = lambda t: [l for l in t.split("\n") if l.startswith("Source:")][0]
        assert src(p1.text) == src(ref.text)

    def test_p3_removes_only_the_source_field(self, small_dataset):
        case = small_dataset.cases[0]
        p3 = render(case, small_dataset, variant="P3", warn_unverified=False)
        assert not _has_section(p3.text, "Source:")
        assert _has_section(p3.text, "Mean Global prediction:")

    def test_p1_leaves_the_preamble_referring_to_a_dropped_field(self, small_dataset):
        """A confound P1 and P3 inherit from the real prompt.

        The reference preamble says "You are given the dataset-wide average
        prediction in 'Mean Global prediction:'". P1 drops that field but, by
        design, does not touch the preamble -- so the prompt still promises a
        section that is gone. Amending the preamble instead would change two
        things at once, which is worse for an arm meant to isolate one. The
        confound is therefore recorded, not silently fixed, and this test pins
        it so it cannot be mistaken for an accident later.
        """
        case = small_dataset.cases[0]
        p1 = render(case, small_dataset, variant="P1", warn_unverified=False)
        assert "Mean Global prediction:" in p1.text          # in the preamble
        assert not _has_section(p1.text, "Mean Global prediction:")  # not as a field

    def test_p2_permutes_but_preserves_the_baseline_gene_set(self, small_dataset):
        from cgablate.pipeline.prompt import mean_global_list

        case = small_dataset.cases[0]
        rng = np.random.default_rng(0)
        p2 = render(case, small_dataset, variant="P2", rng=rng, warn_unverified=False)
        line = [l for l in p2.text.split("\n") if l.startswith("Mean Global")][0]
        # The field is the card's unsigned expression-ranked list, not a signed
        # residual ranking: P2 permutes that list's order and nothing else.
        expected = mean_global_list(case, small_dataset.panel)
        assert set(line.split()[3:]) == set(expected)

    def test_mean_global_field_is_unsigned_and_expression_ranked(self, small_dataset):
        """Guards a Phase 0 error that would invalidate every generation.

        This field was once rendered from ``case.mean_shift.tokens`` -- signed
        +GENE/-GENE residual tokens. The card renders the genes of
        ``max(0, control + mean_delta)`` ranked by expression, unsigned. Only
        the model's *output* carries signs.
        """
        from cgablate.pipeline.prompt import mean_global_list

        case = small_dataset.cases[0]
        ref = render(case, small_dataset, variant="reference", warn_unverified=False)
        line = [l for l in ref.text.split("\n") if l.startswith("Mean Global")][0]
        genes = line.split()[3:]
        assert genes, "the field rendered empty"
        assert not any(g.startswith(("+", "-")) for g in genes)

        panel = small_dataset.panel
        profile = np.maximum(
            0.0, np.asarray(panel.baseline_expression) + np.asarray(case.mean_shift_lfc)
        )
        expected = mean_global_list(case, panel)
        assert tuple(genes) == expected[: len(genes)]
        # Ranked by that profile, highest first, zeros excluded.
        values = [profile[panel.index(g)] for g in genes]
        assert all(a >= b for a, b in zip(values, values[1:]))
        assert all(v > 0 for v in values)

    def test_prompt_ends_with_the_target_cue(self, small_dataset):
        case = small_dataset.cases[0]
        ref = render(case, small_dataset, variant="reference", warn_unverified=False)
        # The model continues from "Target: "; without it nothing cues the list.
        assert ref.text.endswith("Target: ")
        assert ref.text.rstrip().endswith("Target:")

    def test_p5_is_information_preserving(self, small_dataset):
        # P5 is the load-bearing control: it must change formatting only, so the
        # multiset of tokens is identical to the reference prompt's.
        case = small_dataset.cases[0]
        ref = render(case, small_dataset, variant="reference", warn_unverified=False)
        p5 = render(case, small_dataset, variant="P5", warn_unverified=False)
        assert p5.text != ref.text
        assert sorted(p5.text.split()) == sorted(ref.text.split())

    def test_p4_sources_from_a_different_cell_context(self, residual_dominant):
        case = residual_dominant.cases[0]
        rng = np.random.default_rng(0)
        p4 = render(case, residual_dominant, variant="P4", rng=rng, warn_unverified=False)
        line = [l for l in p4.text.split("\n") if l.startswith("Source:")][0]
        assert line.split()[1:] != list(case.source_ranking)

    def test_variants_needing_rng_refuse_without_one(self, small_dataset):
        with pytest.raises(ValueError, match="needs an rng"):
            render(small_dataset.cases[0], small_dataset, variant="P2", warn_unverified=False)

    def test_prompt_hash_tracks_template_and_variant(self, small_dataset):
        case = small_dataset.cases[0]
        a = render(case, small_dataset, PromptTemplate(), warn_unverified=False)
        b = render(
            case, small_dataset, PromptTemplate(preamble="different"), warn_unverified=False
        )
        c = render(case, small_dataset, PromptTemplate(), variant="P1", warn_unverified=False)
        assert len({a.prompt_hash, b.prompt_hash, c.prompt_hash}) == 3

    def test_render_all_covers_every_case(self, small_dataset):
        prompts = render_all(small_dataset, warn_unverified=False)
        assert len(prompts) == len(small_dataset.cases)


class TestGenerationCache:
    def _gen(self, case_id="d/c/p", prompt_hash="h1", revision="m@1"):
        return Generation(
            case_id=case_id,
            prompt_hash=prompt_hash,
            ranking=GeneRanking.from_tokens(["+A", "-B"]),
            raw_text="+A -B",
            model_revision=revision,
        )

    def test_round_trip(self, tmp_path):
        cache = GenerationCache(tmp_path / "gen.jsonl")
        cache.put(self._gen())
        reloaded = GenerationCache(tmp_path / "gen.jsonl")
        assert len(reloaded) == 1
        assert reloaded.get("h1").ranking.tokens == ("+A", "-B")

    def test_put_is_idempotent(self, tmp_path):
        cache = GenerationCache(tmp_path / "gen.jsonl")
        cache.put(self._gen())
        cache.put(self._gen())
        assert len(cache) == 1

    def test_refuses_to_mix_model_revisions_under_one_hash(self, tmp_path):
        # Silently overwriting here would make a sweep's provenance a lie.
        cache = GenerationCache(tmp_path / "gen.jsonl")
        cache.put(self._gen(revision="m@1"))
        with pytest.raises(ValueError, match="refusing to overwrite"):
            cache.put(self._gen(revision="m@2"))

    def test_corrupt_line_is_reported_with_location(self, tmp_path):
        path = tmp_path / "gen.jsonl"
        path.write_text('{"prompt_hash": "h"}\n')
        with pytest.raises(ValueError, match="gen.jsonl:1"):
            len(GenerationCache(path))

    def test_replay_backend_raises_on_miss(self, tmp_path):
        backend = ReplayBackend(GenerationCache(tmp_path / "gen.jsonl"))
        prompt = Prompt(case_id="d/c/p", text="x", prompt_hash="missing")
        with pytest.raises(CacheMiss, match="no cached generation"):
            backend.generate(prompt)

    def test_replay_backend_serves_hits(self, tmp_path):
        cache = GenerationCache(tmp_path / "gen.jsonl")
        cache.put(self._gen())
        backend = ReplayBackend(cache)
        got = backend.generate(Prompt(case_id="d/c/p", text="x", prompt_hash="h1"))
        assert got.ranking.tokens == ("+A", "-B")
