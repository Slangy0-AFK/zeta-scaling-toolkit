"""PyTorch scaling utilities and framework integration."""

from .adapter import ZetaAdapter, ZetaAdapterError, handle_framework_request, handle_request
from .checkpoint import TrialCheckpoint, load_checkpoint, save_checkpoint_atomic
from .core import (
    AsymptoticLRScheduler,
    NonCollapsingAttention,
    calibrate_gain,
    get_isotropic_coords,
    get_scale_invariant_vit_coords,
    make_corrected_linear,
)
from .gqa import GroupedQueryAttention
from .positions import StreamingKVCache, alibi_bias, rotary_embedding, streaming_mask
from .provenance import ExperimentManifest, compute_source_digest, compute_toolkit_source_digest

__version__ = "0.5.2"
__all__ = [
    "ZetaAdapter",
    "ZetaAdapterError",
    "handle_framework_request",
    "handle_request",
    "NonCollapsingAttention",
    "GroupedQueryAttention",
    "AsymptoticLRScheduler",
    "calibrate_gain",
    "get_isotropic_coords",
    "get_scale_invariant_vit_coords",
    "make_corrected_linear",
    "rotary_embedding",
    "alibi_bias",
    "streaming_mask",
    "StreamingKVCache",
    "TrialCheckpoint",
    "load_checkpoint",
    "save_checkpoint_atomic",
    "ExperimentManifest",
    "compute_source_digest",
    "compute_toolkit_source_digest",
]
