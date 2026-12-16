"""Dataset adapters: released data -> the harness interchange format.

One module per dataset. Each is Phase 0 work and each must make its
preprocessing choices explicit and hashable, because a silent mismatch with the
model card's filtering or normalisation invalidates every arm at once
(spec.md Sec. 13).
"""

from .norman import (
    NormanPreprocessing,
    build_norman,
    classify_perturbation,
    parse_guide_identity,
    read_geo_counts,
)

__all__ = [
    "NormanPreprocessing",
    "build_norman",
    "classify_perturbation",
    "parse_guide_identity",
    "read_geo_counts",
]
