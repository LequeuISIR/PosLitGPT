# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.

from __future__ import annotations

from typing import Any

from litgpt.pe.base import BasePositionalEncoding
from litgpt.pe.como import (
    COMO_PARAM_SUBSTRINGS,
    CoMoAPEmbedding,
    CoMoFFN,
    CoMoIndexing,
    CoMoMasking,
    CoMoPositionalEncoding,
    CoMoSettings,
    PCache,
    auto_configure_como_yarn,
    como_state_dict,
    get_cached_causal_self_masks,
    is_como_param_name,
    mark_only_como_as_trainable,
    set_como_mask_mode,
    set_como_mask_temperature,
    set_como_yarn,
    try_flex_soft_attention,
)
from litgpt.pe.multirope import MultiRoPE
from litgpt.pe.rope import (
    StandardRoPE,
    apply_rope,
    apply_rope_interleave,
    batched_index_select,
    build_rope_cache,
    yarn_get_mscale,
)


def build_positional_encoding(config: Any, is_root: bool = True) -> BasePositionalEncoding:
    """Factory to instantiate the appropriate positional encoding module based on config."""
    pe_type = getattr(config, "pe_type", "standard_rope")
    if pe_type in ("standard_rope", "rope", "default", None):
        return StandardRoPE(config)
    if pe_type in ("multirope", "multi_rope"):
        return MultiRoPE(config)
    if pe_type == "como":
        return CoMoPositionalEncoding(config, is_root=is_root)
    raise ValueError(f"Unknown positional encoding type: {pe_type}")


__all__ = [
    "BasePositionalEncoding",
    "StandardRoPE",
    "MultiRoPE",
    "CoMoPositionalEncoding",
    "CoMoSettings",
    "CoMoAPEmbedding",
    "CoMoIndexing",
    "CoMoMasking",
    "CoMoFFN",
    "PCache",
    "COMO_PARAM_SUBSTRINGS",
    "is_como_param_name",
    "mark_only_como_as_trainable",
    "como_state_dict",
    "set_como_mask_mode",
    "set_como_mask_temperature",
    "set_como_yarn",
    "auto_configure_como_yarn",
    "get_cached_causal_self_masks",
    "try_flex_soft_attention",
    "build_positional_encoding",
    "build_rope_cache",
    "apply_rope",
    "apply_rope_interleave",
    "yarn_get_mscale",
    "batched_index_select",
]
