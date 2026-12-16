"""Synthetic datasets and a simulated LM, for exercising the harness.

These are *fixtures*, not science.  Nothing produced here is a CellGemma
result or belongs in the paper; the purpose is to make every arm, null, metric
and bootstrap path in the harness executable and testable before weights,
decoders or real expression data are in hand -- and to give the retraining
protocol something to overfit-check against.

The generative model is deliberately shaped like the thing under test:

    true_lfc(p)  =  mean_shift  +  residual(p)  +  noise

``mean_shift`` is dataset-wide and is the vector handed to the model inside the
prompt (``Mean Global prediction:``).  ``residual(p)`` is the perturbation-specific
part -- the only signal an upstream model could add.  Tuning the share of
variance in ``residual`` therefore moves the decoder floor/ceiling band in a known
direction, which is what the harness tests assert against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..types import Dataset, GenePanel, GeneRanking, Generation, PerturbationCase

__all__ = ["SyntheticSpec", "make_panel", "make_dataset", "SimulatedLM"]


@dataclass(frozen=True)
class SyntheticSpec:
    """Knobs for the synthetic generator."""

    name: str = "synthetic"
    n_genes: int = 300
    n_perturbations: int = 60
    n_cell_contexts: int = 2
    de_genes_per_perturbation: int = 25
    mean_shift_genes: int = 40
    mean_shift_scale: float = 1.0
    residual_scale: float = 1.0
    noise_scale: float = 0.08
    null_effect_fraction: float = 0.1
    test_fraction: float = 0.4
    source_list_length: int = 50
    decoder_name: str = "synthetic"
    assay: str = "synthetic"
    seed: int = 0


def make_panel(spec: SyntheticSpec, rng: np.random.Generator) -> GenePanel:
    genes = tuple(f"G{i:04d}" for i in range(spec.n_genes))
    # Heavy-tailed abundance, detection rate rising with abundance -- so that an
    # expression-matched null has something non-trivial to match on.
    log_expr = rng.normal(loc=1.0, scale=1.2, size=spec.n_genes)
    baseline = np.exp(log_expr)
    detection = 1.0 / (1.0 + np.exp(-(log_expr - 1.0)))
    detection = np.clip(detection + rng.normal(0, 0.03, spec.n_genes), 0.01, 0.999)
    return GenePanel(genes=genes, baseline_expression=baseline, detection_rate=detection)


def _sparse_vector(
    n_genes: int, n_nonzero: int, scale: float, rng: np.random.Generator,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    vec = np.zeros(n_genes, dtype=float)
    if n_nonzero <= 0 or scale == 0.0:
        return vec
    p = None
    if weights is not None:
        p = weights / weights.sum()
    idx = rng.choice(n_genes, size=min(n_nonzero, n_genes), replace=False, p=p)
    vec[idx] = rng.normal(0.0, scale, size=idx.shape[0])
    return vec


def make_dataset(spec: SyntheticSpec | None = None) -> Dataset:
    """Build a synthetic :class:`Dataset` with a known floor/ceiling structure."""
    spec = spec or SyntheticSpec()
    rng = np.random.default_rng(spec.seed)
    panel = make_panel(spec, rng)

    # Abundant genes are likelier to move -- mirrors real DE behaviour and is
    # exactly the confound Sec. 4.1 warns naive shuffles about.
    weights = np.sqrt(panel.baseline_expression)
    mean_shift_lfc = _sparse_vector(
        spec.n_genes, spec.mean_shift_genes, spec.mean_shift_scale, rng, weights
    )
    mean_shift_ranking = GeneRanking.from_lfc(mean_shift_lfc, panel, k=spec.mean_shift_genes)

    contexts = [f"ctx{i}" for i in range(max(1, spec.n_cell_contexts))]
    n_test = int(round(spec.test_fraction * spec.n_perturbations))
    test_ids = set(rng.choice(spec.n_perturbations, size=n_test, replace=False).tolist())

    cases: list[PerturbationCase] = []
    for p in range(spec.n_perturbations):
        context = contexts[p % len(contexts)]
        is_null = rng.random() < spec.null_effect_fraction
        residual = (
            np.zeros(spec.n_genes)
            if is_null
            else _sparse_vector(
                spec.n_genes,
                spec.de_genes_per_perturbation,
                spec.residual_scale,
                rng,
                weights,
            )
        )
        noise = rng.normal(0.0, spec.noise_scale, size=spec.n_genes)
        true_lfc = mean_shift_lfc + residual + noise

        # "Top expressed genes of the baseline cell", jittered per context.
        expr_jitter = panel.baseline_expression * np.exp(
            rng.normal(0, 0.1, spec.n_genes)
        )
        source = tuple(
            panel.genes[i]
            for i in np.argsort(-expr_jitter, kind="stable")[: spec.source_list_length]
        )

        cases.append(
            PerturbationCase(
                dataset=spec.name,
                perturbation=f"PERT{p:04d}",
                cell_context=context,
                split="test" if p in test_ids else "train",
                source_ranking=source,
                mean_shift=mean_shift_ranking,
                mean_shift_lfc=mean_shift_lfc.copy(),
                true_lfc=true_lfc,
                perturbation_description=f"knockout of PERT{p:04d}",
                seen_in_training=p not in test_ids,
            )
        )

    return Dataset(
        name=spec.name,
        panel=panel,
        cases=tuple(cases),
        decoder_name=spec.decoder_name,
        assay=spec.assay,
        notes="synthetic fixture; not a real dataset",
    )


class SimulatedLM:
    """A stand-in for the frozen LM, with a dial from pure copying to oracle.

    ``copy_fraction`` sets how much of the emitted list is lifted straight from
    the supplied ``Mean Global prediction``; ``edit_fidelity`` sets how much of the
    remainder tracks the true residual rather than noise.  A model at
    ``copy_fraction=1`` reproduces the baseline it was handed -- the failure mode
    Sec. 3 is built to detect.
    """

    def __init__(
        self,
        dataset: Dataset,
        copy_fraction: float = 0.5,
        edit_fidelity: float = 0.6,
        list_length: int = 40,
        seed: int = 0,
        model_revision: str = "simulated-lm/v1",
    ) -> None:
        if not 0.0 <= copy_fraction <= 1.0:
            raise ValueError("copy_fraction must be in [0, 1]")
        if not 0.0 <= edit_fidelity <= 1.0:
            raise ValueError("edit_fidelity must be in [0, 1]")
        self.dataset = dataset
        self.copy_fraction = copy_fraction
        self.edit_fidelity = edit_fidelity
        self.list_length = list_length
        self.model_revision = model_revision
        self._rng = np.random.default_rng(seed)

    def generate(self, case: PerturbationCase, prompt_hash: str = "", variant: str = "reference") -> Generation:
        panel = self.dataset.panel
        n_copy = int(round(self.copy_fraction * self.list_length))
        copied = list(case.mean_shift.truncate(n_copy).tokens)

        residual = case.true_residual()
        signal = self.edit_fidelity * residual + (1.0 - self.edit_fidelity) * self._rng.normal(
            0.0, max(np.std(residual), 1e-6), size=residual.shape[0]
        )
        edit_ranking = GeneRanking.from_lfc(signal, panel, k=self.list_length)

        taken = {t[1:] for t in copied}
        tokens = list(copied)
        for token, gene in zip(edit_ranking.tokens, edit_ranking.genes):
            if len(tokens) >= self.list_length:
                break
            if gene not in taken:
                tokens.append(token)
                taken.add(gene)

        ranking = GeneRanking.from_tokens(tokens)
        return Generation(
            case_id=case.case_id,
            prompt_hash=prompt_hash,
            ranking=ranking,
            raw_text=ranking.to_text(),
            model_revision=self.model_revision,
            variant=variant,
        )
