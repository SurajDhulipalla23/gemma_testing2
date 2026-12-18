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

from ..provenance import hash_obj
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
    "StaleGeneration",
    "generate_all",
]


class CacheMiss(KeyError):
    """Raised by :class:`ReplayBackend` when a prompt was never generated."""


class StaleGeneration(ValueError):
    """A cache hit was produced by a different model or decoding setup.

    The prompt hash covers the prompt only. Two runs that differ in
    ``max_new_tokens``, temperature, seed or model revision share it, so without
    this check the first run's output is silently served to the second.
    """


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
    """Decoding from the frozen reference LM, under the card's own settings.

    **This class used to default to greedy decoding with 512 new tokens.** The
    reasoning was that sampling adds a variance component Sec. 7.3 does not
    model -- true, but it makes the arm measure a different system from the one
    whose number is published, and standing rule 4 says to match the published
    metric exactly. The card's inference block is ``do_sample=True``,
    ``temperature=0.7``, ``max_new_tokens=8192``; those are the defaults here
    now, and the sampling variance is handled where it belongs, by seeding and
    by treating generation as a variance source rather than by removing it.

    Three further details of the reference setup, each of which silently
    changes the input or truncates the output if omitted:

    * the prompt is wrapped in the Gemma turn format and tokenised with
      ``add_special_tokens=False`` -- the wrapper already carries ``<bos>``, so
      letting the tokenizer add another doubles it;
    * generation stops at the end-of-turn token as well as EOS;
    * 512 new tokens cannot hold a list the card lets run to 8192, so the old
      default truncated every long generation and scored it as if complete.
    """

    def __init__(
        self,
        model_id: str = "google/cellgemma-e4b",
        revision: str | None = None,
        panel: GenePanel | None = None,
        max_new_tokens: int = 8192,
        dtype: str = "bfloat16",
        device: str = "auto",
        do_sample: bool = True,
        temperature: float = 0.7,
        seed: int | None = None,
        turn_format: str | None = None,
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

        from .prompt import TURN_FORMAT

        self.model_id = model_id
        self.panel = panel
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.temperature = temperature
        self.seed = seed
        self.turn_format = TURN_FORMAT if turn_format is None else turn_format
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

        # The decoding setup is part of what produced a generation, so it
        # belongs in the revision string that the cache guards on. Without it a
        # run capped at 256 new tokens and a run capped at 8192 share a prompt
        # hash, and the truncated list is served to the longer run as though it
        # were complete. top_k/top_p come from the shipped generation_config.
        gcfg = self.model.generation_config
        self.sampling = {
            "do_sample": bool(do_sample),
            "temperature": float(temperature) if do_sample else None,
            "top_k": getattr(gcfg, "top_k", None) if do_sample else None,
            "top_p": getattr(gcfg, "top_p", None) if do_sample else None,
            "max_new_tokens": int(max_new_tokens),
            "seed": seed,
        }
        self.sampling_fingerprint = hash_obj(self.sampling, 12)
        self.model_revision = f"{model_id}@{resolved}#gen={self.sampling_fingerprint}"

        # Stop on end-of-turn as well as EOS. Without the turn token the model
        # runs to max_new_tokens on every case, which is both slow and scored
        # as a truncated list.
        eos = [i for i in [self.tokenizer.eos_token_id] if i is not None]
        eot = self.tokenizer.convert_tokens_to_ids("<turn|>")
        if eot is not None and eot >= 0 and eot != self.tokenizer.unk_token_id:
            eos.append(eot)
        self.eos_token_ids = eos
        self.pad_token_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )

    def release_device_cache(self) -> None:
        """Return the finished generation's KV-cache blocks to the allocator.

        An 8,192-token generation allocates a large KV cache, and the MPS and
        CUDA allocators keep freed blocks in their own pool rather than handing
        them back. Over a long pass the process footprint grows well past the
        weights: measured at **28 GB against 15.5 GB of bfloat16 weights** on a
        36 GB machine, by which point macOS is compressing and swapping and a
        single case takes hours rather than minutes.

        This changes no output. The weights, the sampling settings and the
        per-case seed are untouched; only the allocator's free pool is drained.
        It is a no-op on CPU and whenever the device has no such pool.
        """
        import torch

        device = str(getattr(self.model, "device", "cpu"))
        if device.startswith("mps") and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        elif device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def generate(self, prompt: Prompt) -> Generation:  # pragma: no cover - needs weights
        import torch

        # The turn wrapper supplies <bos>, so the tokenizer must not add another.
        text = self.turn_format.format(prompt=prompt.text)
        inputs = self.tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        ).to(self.model.device)
        if self.seed is not None:
            torch.manual_seed(self.seed)
        kwargs = {}
        if self.do_sample:
            kwargs["temperature"] = self.temperature
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.do_sample,
                eos_token_id=self.eos_token_ids or None,
                pad_token_id=self.pad_token_id,
                **kwargs,
            )
        n_prompt = inputs["input_ids"].shape[1]
        n_new = out.shape[1] - n_prompt
        completion = self.tokenizer.decode(
            out[0, n_prompt:], skip_special_tokens=True
        )
        del out, inputs
        self.release_device_cache()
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
            truncated=n_new >= self.max_new_tokens,
        )


@dataclass
class CachingBackend:
    """Read-through cache around a real backend."""

    backend: LMBackend
    cache: GenerationCache

    @property
    def model_revision(self) -> str:
        return self.backend.model_revision

    strict_revision: bool = True

    def generate(self, prompt: Prompt) -> Generation:
        hit = self.cache.get(prompt.prompt_hash)
        if hit is not None:
            want = self.backend.model_revision
            if self.strict_revision and hit.model_revision != want:
                raise StaleGeneration(
                    f"cached generation for prompt {prompt.prompt_hash} came from "
                    f"{hit.model_revision!r} but this backend is {want!r}. The prompt "
                    "hash does not cover the model or the decoding setup, so serving "
                    "this hit would score one configuration's output as another's -- "
                    "a truncated list as a complete one, for instance. Use a separate "
                    "cache file per configuration."
                )
            return hit
        gen = self.backend.generate(prompt)
        self.cache.put(gen)
        return gen


def generate_all(backend: LMBackend, prompts: Sequence[Prompt]) -> dict[str, Generation]:
    """Generate for a list of prompts, keyed by case id."""
    return {p.case_id: backend.generate(p) for p in prompts}
