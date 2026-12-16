"""Decoders and the single shared retraining protocol."""

from .base import DecoderInfo, ExpressionDecoder, SideChannelAudit, ZeroDecoder
from .encoding import RankEncoding, encode, encode_many
from .ridge import RidgeDecoder
from .training import (
    MIN_SEEDS,
    DecoderTrainingConfig,
    TrainingRecord,
    assert_enough_seeds,
    assert_shared_protocol,
    train_decoder,
    train_seeds,
)

__all__ = [
    "DecoderInfo",
    "ExpressionDecoder",
    "SideChannelAudit",
    "ZeroDecoder",
    "RankEncoding",
    "encode",
    "encode_many",
    "RidgeDecoder",
    "DecoderTrainingConfig",
    "TrainingRecord",
    "train_decoder",
    "train_seeds",
    "assert_shared_protocol",
    "assert_enough_seeds",
    "MIN_SEEDS",
]

from .shipped import (  # noqa: E402
    ShippedDecoderConfig,
    ShippedExpressionDecoder,
    ranking_features,
)

__all__ += ["ShippedExpressionDecoder", "ShippedDecoderConfig", "ranking_features"]
