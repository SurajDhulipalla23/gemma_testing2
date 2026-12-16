"""LM serving backends.

Weights stay frozen (Sec. 14): nothing here fine-tunes anything.  Four backends:

``ReplayBackend``      cache-only; raises on a miss.  Use for re-running arms.
``SimulatedBackend``   the synthetic fixture LM, for harness tests.
``HuggingFaceBackend`` the real thing; needs `transformers`, weights and a GPU.
``CachingBackend``     wraps any of the above with a :class:`GenerationCache`.

The split matters because Sec. 4's arms must be reproducible from cache long
after the GPU is gone, and because a test run must never be able to silently
reach for real weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from ..types import Generation, GenePanel, Prompt
from .cache import GenerationCache
from .parse import ParseReport, parse_ranking

__all__ = [
    "LMBackend",
    "ReplayBackend",
    "SimulatedBackend",
    "HuggingFaceBackend",
    "CachingBackend",
    "CacheMiss",
    "generate_all",
]


class CacheMiss(KeyError):
    """Raised by :class:`ReplayBackend` when a prompt was never generated."""


class LMBackend(Protocol):
    """Anything that turns a rendered prompt into a parsed ranking."""

    model_revision: str

    def generate(self, prompt: Prompt) -> Generation: ...


@dataclass
class ReplayBackend:
    """Serve only from cache.  A miss is an error, never a silent regeneration."""

    cache: GenerationCache
    model_revision: str = "replay"

    def generate(self, prompt: Prompt) -> Generation:
        hit = self.cache.get(prompt.prompt_hash)
        if hit is None:
            raise CacheMiss(
                f"no cached generation for prompt {prompt.prompt_hash} "
                f"(case {prompt.case_id}, variant {prompt.variant}). "
                "Run the generation step for this variant first."
            )
        return hit


@dataclass
class SimulatedBackend:
    """Wrap the synthetic fixture LM so tests exercise the real serving path."""

    simulator: object  # cgablate.data.synthetic.SimulatedLM
    dataset: object  # cgablate.types.Dataset
    model_revision: str = "simulated-lm/v1"

    def generate(self, prompt: Prompt) -> Generation:
        case = self.dataset.case(prompt.case_id)  # type: ignore[attr-defined]
        return self.simulator.generate(  # type: ignore[attr-defined]
            case, prompt_hash=prompt.prompt_hash, variant=prompt.variant
        )


class HuggingFaceBackend:
    """Greedy decoding from a frozen causal LM.

    Kept thin on purpose: the decoding settings are part of the experiment and
    belong in a config, not hard-coded here.  Defaults are greedy because a
    sampled ranking would add a variance component the Sec. 7.3 statistical
    plan does not model.
    """

    def __init__(
        self,
        model_id: str = "google/cellgemma-e4b",
        revision: str | None = None,
        panel: GenePanel | None = None,
        max_new_tokens: int = 512,
        dtype: str = "bfloat16",
        device: str = "auto",
        do_sample: bool = False,
        max_list_length: int | None = None,
    ) -> None:
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - needs real deps
            raise ImportError(
                "HuggingFaceBackend needs `torch` and `transformers`. "
                "Install the gpu extra: pip install -e '.[gpu]'"
            ) from exc

        import torch

        self.model_id = model_id
        self.panel = panel
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.max_list_length = max_list_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            torch_dtype=getattr(torch, dtype),
            device_map=device,
        )
        self.model.eval()
        resolved = getattr(self.model.config, "_commit_hash", None) or revision or "main"
        self.model_revision = f"{model_id}@{resolved}"

    def generate(self, prompt: Prompt) -> Generation:  # pragma: no cover - needs weights
        import torch

        inputs = self.tokenizer(prompt.text, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.do_sample,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        completion = self.tokenizer.decode(
            out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        ranking, report = parse_ranking(
            completion, panel=self.panel, max_length=self.max_list_length
        )
        return Generation(
            case_id=prompt.case_id,
            prompt_hash=prompt.prompt_hash,
            ranking=ranking,
            raw_text=completion,
            model_revision=self.model_revision,
            variant=prompt.variant,
            truncated=out.shape[1] - inputs["input_ids"].shape[1] >= self.max_new_tokens,
        )


@dataclass
class CachingBackend:
    """Read-through cache around a real backend."""

    backend: LMBackend
    cache: GenerationCache

    @property
    def model_revision(self) -> str:
        return self.backend.model_revision

    def generate(self, prompt: Prompt) -> Generation:
        hit = self.cache.get(prompt.prompt_hash)
        if hit is not None:
            return hit
        gen = self.backend.generate(prompt)
        self.cache.put(gen)
        return gen


def generate_all(backend: LMBackend, prompts: Sequence[Prompt]) -> dict[str, Generation]:
    """Generate for a list of prompts, keyed by case id."""
    return {p.case_id: backend.generate(p) for p in prompts}
