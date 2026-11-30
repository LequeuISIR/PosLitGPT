# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.

"""Full definition of a decoder-only transformer-based language model, all of it in this single file.

Based on the nanoGPT implementation: https://github.com/karpathy/nanoGPT and
https://github.com/EleutherAI/gpt-neox/tree/main/megatron/model.
"""

import math
from functools import partial
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from typing_extensions import Self

from litgpt.config import Config
from litgpt.pe import (
    BasePositionalEncoding,
    CoMoFFN,
    CoMoIndexing,
    CoMoMasking,
    CoMoPositionalEncoding,
    PCache,
    build_positional_encoding,
    get_cached_causal_self_masks,
    try_flex_soft_attention,
)
from litgpt.pe import (
    StandardRoPE as StandardRoPE,
)
from litgpt.pe import (
    apply_rope as apply_rope,
)
from litgpt.pe import (
    apply_rope_interleave as apply_rope_interleave,
)
from litgpt.pe import (
    build_rope_cache as build_rope_cache,
)
from litgpt.pe import (
    yarn_get_mscale as yarn_get_mscale,
)
from litgpt.scripts.convert_hf_checkpoint import qkv_reassemble


class GPT(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        assert config.padded_vocab_size is not None
        self.config = config

        self.lm_head = nn.Linear(config.n_embd, config.padded_vocab_size, bias=config.lm_head_bias)
        self.pe = build_positional_encoding(config, is_root=True)
        is_como = isinstance(self.pe, CoMoPositionalEncoding)
        use_shared_como_ffn = is_como and self.pe.como_settings.share_ffn and self.pe.como_settings.enable_ffn
        if use_shared_como_ffn:
            como_s = self.pe.como_settings
            ffn_scale = (
                como_s.ffn_residual_scale
                if como_s.ffn_residual_scale is not None
                else 1.0 / (como_s.orig_max_pos * math.sqrt(max(1, config.n_layer - 1)))
            )
            self.shared_como_ffn: CoMoFFN | None = CoMoFFN(
                como_s.d_pos,
                config.n_embd,
                como_s.d_proj,
                residual_scale=ffn_scale,
                yarn_scale=como_s.yarn_scale,
                yarn_rescale_index=como_s.yarn_rescale_index,
            )
        else:
            self.shared_como_ffn = None
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.padded_vocab_size, config.n_embd),
                h=nn.ModuleList(
                    Block(
                        config,
                        block_idx,
                        pe=build_positional_encoding(config, is_root=False),
                        use_shared_como_ffn=use_shared_como_ffn,
                    )
                    for block_idx in range(config.n_layer)
                ),
                ln_f=config.norm_class(config.n_embd, eps=config.norm_eps),
            )
        )
        self.mask_cache: torch.Tensor | None = None
        self.max_seq_length = self.config.block_size
        self.record_como_stats: bool = False
        self.last_como_p_states: list[torch.Tensor] = []
        if is_como:
            self.init_como_weights()

    @property
    def cos(self) -> torch.Tensor | None:
        return getattr(self.pe, "cos", None)

    @cos.setter
    def cos(self, value: torch.Tensor | None) -> None:
        if hasattr(self, "pe"):
            self.pe.cos = value
        else:
            self.__dict__["cos"] = value

    @property
    def sin(self) -> torch.Tensor | None:
        return getattr(self.pe, "sin", None)

    @sin.setter
    def sin(self, value: torch.Tensor | None) -> None:
        if hasattr(self, "pe"):
            self.pe.sin = value
        else:
            self.__dict__["sin"] = value

    @property
    def max_seq_length(self) -> int:
        return self._max_seq_length

    @max_seq_length.setter
    def max_seq_length(self, value: int) -> None:
        """
        When doing inference, the sequences used might be shorter than the model's context length.
        This allows setting a smaller number to avoid allocating unused memory
        """
        if value > self.config.block_size:
            raise ValueError(
                f"Cannot attend to {value}, block size is only {self.config.block_size}."
                " This is likely because the input text exceeds the supported context length of this model."
            )
        self._max_seq_length = value
        if not hasattr(self.pe, "cos") or self.pe.cos is None:
            # first call
            self.pe.reset_parameters(value)
        # override
        elif value != self.pe.cos.size(0):
            self.pe.reset_parameters(value, device=self.pe.cos.device)
        # the mask and kv cache size will get updated on `set_kv_cache`. we cannot update it here because we don't know
        # if the kv cache is expected
        if self.mask_cache is not None and self.mask_cache.shape[-1] < value:
            print(
                f"Warning: KV cache has length {self.mask_cache.shape[-1]} < {value} = max_seq_length. Call 'set_kv_cache' before doing any forwards!"
            )

    def reset_parameters(self) -> None:
        # Trigger resetting the positional encoding cache
        device = self.pe.cos.device if (hasattr(self.pe, "cos") and self.pe.cos is not None) else None
        self.pe.reset_parameters(self.max_seq_length, device=device)

    def _init_weights(self, module: nn.Module) -> None:
        """Meant to be used with `gpt.apply(gpt._init_weights)`."""
        if isinstance(module, GroupedTopkRouter):
            torch.nn.init.normal_(module.weight.data, mean=0.0, std=0.02)
        elif isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        input_pos: torch.Tensor | None = None,
        input_pos_maxp1: int | torch.Tensor | tuple[int, ...] | list[int] | None = None,
        lm_head_chunk_size: int = 0,
        cache_pos: torch.Tensor | None = None,
        pe_pos: torch.Tensor | None = None,
    ) -> torch.Tensor | list[torch.Tensor]:
        """
        If `input_pos` (or `cache_pos`) is provided, the KV cache uses K and V vectors for
        positions smaller than entries in `cache_pos`. For efficiency, pass
        `input_pos_maxp1` as `max(cache_pos) + 1` if already available from
        your forward algorithm. This slices the KV cache buffers and speeds
        up multi-head attention.

        Without `input_pos_maxp1`, the computation uses the full KV cache
        (`max_seq_length`) with masking applied. Note that inferring
        `input_pos_maxp1` from `cache_pos` causes graph breaks and prevents
        compilation.

        Args:
            idx: Token indices of input sequences, shape `(B, T)`, where `B`
                is batch size.
            input_pos: Optional. Positions of input tokens (used for both cache
                and PE if `cache_pos`/`pe_pos` are not explicitly provided).
                Can have shape `(T,)`, `(T, 1)`, `(B, T)`, or `(B, T, 1)`.
            input_pos_maxp1: Optional. Physical memory bound (`int` or length-1
                collection/tensor for L=1).
            lm_head_chunk_size: Optional. If `lm_head_chunk_size > 0`, the final
                `lm_head` computation is done in chunks of this size.
            cache_pos: Optional. Physical 1D slot index in KV-cache.
            pe_pos: Optional. Position coordinates for positional encoding. Can have shape
                `(T,)`, `(T, L)`, `(B, T)`, or `(B, T, L)`.

        Returns:
            Logit outputs, shape `(B, T, config.padded_vocab_size)`. If
            `lm_head_chunk_size > 0`, this is a list of chunks of shape
            `(B, lm_head_chunk_size, config.padded_vocab_size)`, the final
            entry can be shorter.

        """
        T = idx.size(1)
        if self.max_seq_length < T:
            raise ValueError(f"Cannot forward sequence of length {T}, max seq length is only {self.max_seq_length}.")

        # Decouple / resolve cache_pos and pe_pos
        if pe_pos is None and input_pos is not None:
            pe_pos = input_pos
        if cache_pos is None and input_pos is not None:
            # If input_pos has multi-coordinate positions (dim > 2 or (T, L) with L > 1),
            # fallback cache_pos to standard 1D sequential positions [0..T-1]
            if input_pos.dim() > 2 and input_pos.shape[-1] > 1:
                cache_pos = torch.arange(T, device=input_pos.device)
            elif (
                input_pos.dim() == 2
                and input_pos.shape[0] == T
                and input_pos.shape[1] > 1
                and input_pos.shape[0] != idx.shape[0]
            ):
                cache_pos = torch.arange(T, device=input_pos.device)
            else:
                cache_pos = input_pos

        # Normalize input_pos_maxp1 if given as tuple/list/tensor of length 1 (L=1 case)
        if input_pos_maxp1 is not None and not isinstance(input_pos_maxp1, int):
            if isinstance(input_pos_maxp1, torch.Tensor):
                input_pos_maxp1 = (
                    int(input_pos_maxp1.item()) if input_pos_maxp1.numel() == 1 else int(input_pos_maxp1[0].item())
                )
            elif isinstance(input_pos_maxp1, (list, tuple)) and len(input_pos_maxp1) > 0:
                input_pos_maxp1 = int(input_pos_maxp1[0])

        if cache_pos is not None:  # use the kv cache
            # If cache_pos has shape (T, 1) or (B, T, 1) (L=1 case), squeeze the trailing dimension
            if cache_pos.dim() >= 2 and cache_pos.shape[-1] == 1:
                cache_pos = cache_pos.squeeze(-1)

            if cache_pos.dim() > 2:
                raise ValueError(f"cache_pos must have 1 or 2 dimensions, cache_pos.shape = {cache_pos.shape}")
            if cache_pos.shape[-1] != T:
                raise ValueError(f"cache_pos.shape[-1] = {cache_pos.shape[-1]} != {T} = idx.shape[1], must be the same")

            if self.mask_cache is None:
                raise TypeError("You need to call `gpt.set_kv_cache()`")
            mask = batched_index_select(self.mask_cache, 2, cache_pos)
            if mask.dim() > 4:
                # the mask cache has a batch dim of 1 in addition to the one
                # we get if cache_pos has a batch dimension
                mask = mask.view(*(mask.shape[0:1] + mask.shape[2:]))
            if input_pos_maxp1 is not None:
                # Shorten final dimension so it just covers all `cache_pos` entries
                if input_pos_maxp1 > self.max_seq_length:
                    raise ValueError(f"Positions in 'input_pos_maxp1' must be in [0,{self.max_seq_length})")
                mask = mask[..., :input_pos_maxp1]
        else:
            mask = None  # defaults to causal mask
            input_pos_maxp1 = None

        cos, sin = self.pe.get_cos_sin(pe_pos, seq_len=T, device=idx.device, batch_size=idx.size(0))

        x = self.transformer.wte(idx)  # token embeddings of shape (B, T, n_embd)
        x = self.pe.apply_to_embeddings(x, pos=pe_pos)
        if self.config.scale_embeddings:
            x = x * torch.tensor(self.config.n_embd**0.5, dtype=x.dtype)

        is_como = isinstance(self.pe, CoMoPositionalEncoding)
        p: torch.Tensor | None = None
        if is_como:
            pos_for_ap = cache_pos if cache_pos is not None else pe_pos
            p = self.pe.embed_positions(pos_for_ap, seq_len=T, batch_size=idx.size(0), device=idx.device)
            if self.record_como_stats:
                self.last_como_p_states = [p.detach().float().cpu()]

        n_blocks = len(self.transformer.h)
        for block_idx, block in enumerate(self.transformer.h):
            cos_blk = cos[..., self.config.rope_indices[block_idx]] if self.config.rope_indices is not None else cos
            sin_blk = sin[..., self.config.rope_indices[block_idx]] if self.config.rope_indices is not None else sin
            if is_como:
                x, p = block(
                    x,
                    cos_blk,
                    sin_blk,
                    mask,
                    input_pos=cache_pos,
                    input_pos_maxp1=input_pos_maxp1,
                    cache_pos=cache_pos,
                    p=p,
                    shared_como_ffn=self.shared_como_ffn,
                    record_como_stats=self.record_como_stats,
                )
                if self.record_como_stats and p is not None and block_idx < n_blocks - 1:
                    self.last_como_p_states.append(p.detach().float().cpu())
            else:
                x = block(
                    x,
                    cos_blk,
                    sin_blk,
                    mask,
                    input_pos=cache_pos,
                    input_pos_maxp1=input_pos_maxp1,
                    cache_pos=cache_pos,
                )
        x = self.transformer.ln_f(x)
        clamp_head = (
            partial(do_softcapping, thresh=self.config.final_logit_softcapping)
            if self.config.final_logit_softcapping is not None
            else nn.Identity()
        )
        if lm_head_chunk_size > 0:
            # chunk the lm head logits to reduce the peak memory used by autograd
            return [clamp_head(self.lm_head(x_i)) for x_i in x.split(lm_head_chunk_size, dim=1)]
        else:
            return clamp_head(self.lm_head(x))  # (B, T, padded_vocab_size)

    @torch.no_grad()
    def init_como_weights(self, reinit_p_init: bool = False) -> None:
        """Initializes all CoMo submodules for exact Step-0 identity to standard linear RoPE.

        - Indexing heads W_ind initialized via closed-form OLS on low-frequency AP embeddings.
        - Semantic-Position SwiGLU output projections W_down zero-initialized.
        - Masking thresholds tau initialized to tau_init (default 0.0 -> 100% token retention).
        """
        if not isinstance(self.pe, CoMoPositionalEncoding) or self.pe.ap_embedding is None:
            return
        if self.pe.ap_embedding.delta_p_init.device.type == "meta":
            return

        self.pe.ap_embedding.reset_p_init(reinit_base=reinit_p_init)

        self.pe.ap_embedding.reset_inv_freq()
        w_ols = self.pe.ap_embedding.compute_ols_init_weights()
        for block in self.transformer.h:
            if getattr(block.attn, "como_indexing", None) is not None:
                block.attn.como_indexing.reset_inv_freq()
                block.attn.como_indexing.init_from_ols(w_ols)
            if getattr(block.attn, "como_masking", None) is not None:
                block.attn.como_masking.reset_como_parameters()
            if getattr(block, "como_ffn", None) is not None:
                block.como_ffn.reset_como_parameters()
        if self.shared_como_ffn is not None:
            self.shared_como_ffn.reset_como_parameters()

    def get_como_aux_loss(self) -> torch.Tensor:
        """Returns the mean differentiable token retention rate L_sparse across all layers and heads."""
        retentions: list[torch.Tensor] = []
        for block in self.transformer.h:
            masking = getattr(block.attn, "como_masking", None)
            if masking is not None and masking.last_mean_retention is not None:
                retentions.append(masking.last_mean_retention)
        if not retentions:
            return torch.tensor(0.0, device=self.lm_head.weight.device, dtype=torch.float32)
        return torch.stack(retentions, dim=0).mean()

    def get_como_diagnostics(self) -> dict[str, Any]:
        """Collects per-layer CoMo diagnostics (indices, p_states, tau, retention rates, mask probs)."""
        diag: dict[str, Any] = {
            "indices": [],
            "p_states": list(self.last_como_p_states),
            "tau": [],
            "mean_retention": [],
            "hard_retention": [],
            "mask_probs": [],
        }
        for block in self.transformer.h:
            diag["indices"].append(getattr(block.attn, "last_como_indices", None))
            masking = getattr(block.attn, "como_masking", None)
            if masking is not None:
                diag["tau"].append(masking.effective_tau().detach().float().cpu())
                diag["mean_retention"].append(
                    masking.last_mean_retention.detach().float().cpu()
                    if masking.last_mean_retention is not None
                    else None
                )
                diag["hard_retention"].append(
                    masking.last_hard_retention.detach().float().cpu()
                    if masking.last_hard_retention is not None
                    else None
                )
                diag["mask_probs"].append(
                    masking.last_mask_probs.detach().float().cpu() if masking.last_mask_probs is not None else None
                )
            else:
                diag["tau"].append(None)
                diag["mean_retention"].append(None)
                diag["hard_retention"].append(None)
                diag["mask_probs"].append(None)
        return diag

    def clear_como_state(self) -> None:
        """Clears cached CoMo runtime tensors (auxiliary retention & diagnostics) to free graph references."""
        self.last_como_p_states = []
        for block in self.transformer.h:
            if hasattr(block.attn, "last_como_indices"):
                block.attn.last_como_indices = None
            masking = getattr(block.attn, "como_masking", None)
            if masking is not None:
                masking.last_mean_retention = None
                masking.last_hard_retention = None
                masking.last_mask_probs = None

    @classmethod
    def from_name(cls, name: str, **kwargs: Any) -> Self:
        return cls(Config.from_name(name, **kwargs))

    def rope_cache(self, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        return self.pe.rope_cache(seq_len=self.max_seq_length, device=device)

    def rope_cache_length(self) -> int:
        """
        Extract the head dimension (n_elem) from RoPE cache regardless of shape.

        The RoPE cache can have different shapes depending on model configuration:
        - Standard RoPE: (seq_len, n_elem) - 2D tensor
        - Dual RoPE (local/global): (seq_len, n_elem, 2) - 3D tensor

        Returns:
            int: n_elem (head dimension for RoPE)
        """
        return self.cos.size(1)

    def set_kv_cache(
        self,
        batch_size: int,
        max_seq_length: int | None = None,
        rope_cache_length: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        if rope_cache_length is None:
            rope_cache_length = self.rope_cache_length()

        if max_seq_length is None:
            max_seq_length = self.max_seq_length

        is_como = isinstance(self.pe, CoMoPositionalEncoding)
        p_dtype = dtype
        if p_dtype is None and is_como and self.pe.ap_embedding is not None:
            p_dtype = self.pe.ap_embedding.p_init.dtype

        # initialize the kv cache (and optional CoMo PCache) for all blocks
        for block in self.transformer.h:
            block.attn.kv_cache = block.attn.build_kv_cache(
                batch_size,
                max_seq_length,
                rope_cache_length,
                device,
                dtype,
            )
            if is_como and getattr(block.attn, "como_masking", None) is not None:
                block.attn.p_cache = PCache(
                    batch_size=batch_size,
                    max_seq_length=max_seq_length,
                    d_pos=self.pe.como_settings.d_pos,
                    device=device,
                    dtype=p_dtype,
                )

        if self.mask_cache is None or self.mask_cache.size(3) != max_seq_length:
            # passing `attn_mask` to SDPA disables the flash implementation. since we only need the mask
            # for the kv-cache support (only during inference), we only create it in that situation
            self.mask_cache = build_mask_cache(max_seq_length, device)

    def clear_kv_cache(self) -> None:
        self.mask_cache = None
        for block in self.transformer.h:
            block.attn.kv_cache = None
            if hasattr(block.attn, "p_cache"):
                block.attn.p_cache = None


class Block(nn.Module):
    def __init__(
        self,
        config: Config,
        block_idx: int,
        pe: BasePositionalEncoding | None = None,
        use_shared_como_ffn: bool = False,
    ) -> None:
        super().__init__()
        if not config.parallel_residual and config.shared_attention_norm:
            raise NotImplementedError(
                "No checkpoint amongst the ones we support uses this configuration"
                " (non-parallel residual and shared attention norm)."
            )

        self.norm_1 = nn.Identity() if not config.norm_1 else config.norm_class(config.n_embd, eps=config.norm_eps)
        self.pe = pe if pe is not None else build_positional_encoding(config, is_root=False)
        self.attn = (
            CausalSelfAttention(config, block_idx, pe=self.pe)
            if not config.latent_attention
            else MultiheadLatentAttention(config, block_idx, pe=self.pe)
        )
        self.post_attention_norm = (
            config.norm_class(config.n_embd, eps=config.norm_eps) if config.post_attention_norm else nn.Identity()
        )
        self.norm_2 = (
            nn.Identity()
            if not config.norm_2
            else (None if config.shared_attention_norm else config.norm_class(config.n_embd, eps=config.norm_eps))
        )
        self.mlp = config.mlp_class(config)
        if config.first_k_dense_replace is not None and block_idx < config.first_k_dense_replace:
            self.mlp = LLaMAMLP(config)
        self.post_mlp_norm = (
            config.norm_class(config.n_embd, eps=config.norm_eps) if config.post_mlp_norm else nn.Identity()
        )

        self.como_ffn: CoMoFFN | None = None
        if (
            isinstance(self.pe, CoMoPositionalEncoding)
            and self.pe.como_settings.enable_ffn
            and not use_shared_como_ffn
            and block_idx < config.n_layer - 1
        ):
            como_s = self.pe.como_settings
            ffn_scale = (
                como_s.ffn_residual_scale
                if como_s.ffn_residual_scale is not None
                else 1.0 / (como_s.orig_max_pos * math.sqrt(max(1, config.n_layer - 1)))
            )
            self.como_ffn = CoMoFFN(
                como_s.d_pos,
                config.n_embd,
                como_s.d_proj,
                residual_scale=ffn_scale,
                yarn_scale=como_s.yarn_scale,
                yarn_rescale_index=como_s.yarn_rescale_index,
            )

        self.config = config
        self.block_idx = block_idx

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor | None = None,
        input_pos: torch.Tensor | None = None,
        input_pos_maxp1: int | torch.Tensor | tuple[int, ...] | list[int] | None = None,
        cache_pos: torch.Tensor | None = None,
        p: torch.Tensor | None = None,
        shared_como_ffn: CoMoFFN | None = None,
        record_como_stats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Non-parallel residual       Parallel residual
           ┌─ x                     ┌─ x ──────────────────┐             Note: if `shared_attention_norm` is True,
           │  ↓                     │  ↓                   ↓                   the output from `norm_1` is reused
           │  norm_1                │  norm_1  ───────►    norm_2
           │  ↓                     │  ↓                   ↓
           │  attn                  │  attn                MLP
           │  ↓                     │  ↓                   ↓
           |  post_attn_norm        |  post_attn_norm      post_mlp_norm
           |  ↓                     |  ↓                   ↓
        ┌─ └► +                     └► + ◄─────────────────┘
        |     ↓
        │     norm_2
        │     ↓
        │     MLP
        │     ↓
        |     post_mlp_norm
        |     ↓
        └───► +
        """
        if cache_pos is None:
            cache_pos = input_pos
        if cache_pos is not None and cache_pos.dim() >= 2 and cache_pos.shape[-1] == 1:
            cache_pos = cache_pos.squeeze(-1)
        if input_pos_maxp1 is not None and not isinstance(input_pos_maxp1, int):
            if isinstance(input_pos_maxp1, torch.Tensor):
                input_pos_maxp1 = (
                    int(input_pos_maxp1.item()) if input_pos_maxp1.numel() == 1 else int(input_pos_maxp1[0].item())
                )
            elif isinstance(input_pos_maxp1, (list, tuple)) and len(input_pos_maxp1) > 0:
                input_pos_maxp1 = int(input_pos_maxp1[0])

        x_normed = self.norm_1(x)
        if p is not None:
            attention_output = self.attn(
                x_normed,
                cos,
                sin,
                mask,
                input_pos=cache_pos,
                input_pos_maxp1=input_pos_maxp1,
                cache_pos=cache_pos,
                p=p,
                record_como_stats=record_como_stats,
            )
        else:
            attention_output = self.attn(
                x_normed,
                cos,
                sin,
                mask,
                input_pos=cache_pos,
                input_pos_maxp1=input_pos_maxp1,
                cache_pos=cache_pos,
            )
        attention_output = self.post_attention_norm(attention_output)

        if self.config.parallel_residual:
            if not self.config.shared_attention_norm:
                x_normed = self.norm_2(x)
            x = attention_output + x
        else:
            x = attention_output + x
            x_normed = self.norm_2(x)

        x_out = self.post_mlp_norm(self.mlp(x_normed)) + x
        if p is not None:
            if self.block_idx < self.config.n_layer - 1:
                ffn_p = self.como_ffn if self.como_ffn is not None else shared_como_ffn
                if ffn_p is not None:
                    p = ffn_p(p, x_normed)
            return x_out, p
        return x_out


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        config: Config,
        block_idx: int,
        pe: BasePositionalEncoding | None = None,
    ) -> None:
        super().__init__()
        self.pe = pe if pe is not None else build_positional_encoding(config, is_root=False)
        # key, query and value projections for all heads, but in a batch
        self.qkv = nn.Linear(
            config.n_embd,
            (config.n_head + 2 * config.n_query_groups) * config.head_size,  # support for grouped/multi queries
            bias=config.bias or config.attn_bias,
        )
        # output projection
        self.proj = nn.Linear(config.head_size * config.n_head, config.n_embd, bias=config.bias)
        # disabled by default
        self.kv_cache: KVCache | None = None
        self.p_cache: PCache | None = None
        self.como_indexing: CoMoIndexing | None = None
        self.como_masking: CoMoMasking | None = None
        self.last_como_indices: torch.Tensor | None = None
        if isinstance(self.pe, CoMoPositionalEncoding):
            como_s = self.pe.como_settings
            if como_s.enable_indexing:
                self.como_indexing = CoMoIndexing(config, como_s)
            if como_s.enable_masking:
                n_mask_heads = config.n_query_groups if como_s.gqa_mask_mode == "kv_group" else config.n_head
                self.como_masking = CoMoMasking(n_mask_heads, como_s)

        self.apply_sliding_window_attention = False
        if config.sliding_window_size is not None and config.sliding_window_indices is not None:
            self.apply_sliding_window_attention = config.sliding_window_indices[block_idx]

        if config.norm_qk:
            norm_q_size = config.n_head * config.head_size if config.norm_qk_type == "olmo2" else config.head_size
            norm_k_size = (
                config.n_query_groups * config.head_size if config.norm_qk_type == "olmo2" else config.head_size
            )
            self.norm_q = config.norm_class(norm_q_size, eps=config.norm_eps)
            self.norm_k = config.norm_class(norm_k_size, eps=config.norm_eps)
        else:
            self.norm_q = self.norm_k = None

        if config.rope_adjustments is not None:
            mscale_all_dim = config.rope_adjustments.get("mscale_all_dim", None)
            scaling_factor = config.rope_adjustments.get("factor", None)
            if mscale_all_dim and scaling_factor:  # YaRN
                self.mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
            else:
                self.mscale = 1.0
        else:
            self.mscale = 1.0

        self.config = config
        self.block_idx = block_idx

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor | None = None,
        input_pos: torch.Tensor | None = None,
        input_pos_maxp1: int | torch.Tensor | tuple[int, ...] | list[int] | None = None,
        cache_pos: torch.Tensor | None = None,
        p: torch.Tensor | None = None,
        record_como_stats: bool = False,
    ) -> torch.Tensor:
        # Notation:
        # - B          | batch size
        # - T          | time-step (sequence length)
        # - C          | model's embeddings size (n_embd)
        # - C*         | attentions's embeddings size
        # - hs         | head size
        # - nh_(q,k,v) | number of heads for query, key and value
        # - n_query_groups = nh_k = nh_v | number of query groups sharing key and value heads
        # alternative notation: num_kv_groups = n_query_groups
        # ┌───┐┌───┐┌───┐┌───┐     ┌───┐    ┌───┐             ┌───┐
        # │ v ││ v ││ v ││ v │     │ v │    │ v │             │ v │
        # └───┘└───┘└───┘└───┘     └───┘    └───┘             └───┘
        #   │    │    │    │         │        │                 │
        # ┌───┐┌───┐┌───┐┌───┐     ┌───┐    ┌───┐             ┌───┐
        # │ k ││ k ││ k ││ k │     │ k │    │ k │             │ k │
        # └───┘└───┘└───┘└───┘     └───┘    └───┘             └───┘
        #   │    │    │    │      ┌──┴──┐  ┌──┴──┐      ┌────┬──┴─┬────┐
        # ┌───┐┌───┐┌───┐┌───┐  ┌───┐┌───┐┌───┐┌───┐  ┌───┐┌───┐┌───┐┌───┐
        # │ q ││ q ││ q ││ q │  │ q ││ q ││ q ││ q │  │ q ││ q ││ q ││ q │
        # └───┘└───┘└───┘└───┘  └───┘└───┘└───┘└───┘  └───┘└───┘└───┘└───┘
        # ◀──────────────────▶  ◀──────────────────▶  ◀──────────────────▶
        #         MHA                    GQA                   MQA
        #   n_query_groups=4       n_query_groups=2      n_query_groups=1
        #
        # credit https://arxiv.org/pdf/2305.13245.pdf
        if cache_pos is None:
            cache_pos = input_pos
        if cache_pos is not None and cache_pos.dim() >= 2 and cache_pos.shape[-1] == 1:
            cache_pos = cache_pos.squeeze(-1)
        if input_pos_maxp1 is not None and not isinstance(input_pos_maxp1, int):
            if isinstance(input_pos_maxp1, torch.Tensor):
                input_pos_maxp1 = (
                    int(input_pos_maxp1.item()) if input_pos_maxp1.numel() == 1 else int(input_pos_maxp1[0].item())
                )
            elif isinstance(input_pos_maxp1, (list, tuple)) and len(input_pos_maxp1) > 0:
                input_pos_maxp1 = int(input_pos_maxp1[0])

        head_size = self.config.head_size
        n_head = self.config.n_head
        n_query_groups = self.config.n_query_groups
        B, T, C = x.size()  # batch size, sequence length, embedding dimensionality (n_embd)

        # Perform a single multiplication operation using a combined QKV matrix to calculate `query`, `key`, and `value`
        # instead of individually multiplying the input `x` with the respective weight matrices.
        qkv = self.qkv(x)  # (B, T, 3xC*)

        # Define query, key and value sizes.
        # If grouped/multi query is enabled, these sizes are not equal (see the diagram above).
        query_size = n_head * head_size
        key_size = value_size = n_query_groups * head_size
        # Split qkv into query, key and value matrices.
        q, k, v = qkv.split((query_size, key_size, value_size), dim=-1)  # 3x(B, T, C*)

        if self.config.norm_qk and self.config.norm_qk_type == "olmo2":
            q = self.norm_q(q)
            k = self.norm_k(k)

        # To place the num_heads (nh) dimension right after the batch (B) dimension, the first step is to decouple the
        # embedding size (C) into num_heads (nh) and head_size (hs).

        # The original GQA paper is followed here and the term query groups is used.
        # alternative notation: Query groups are also referred to as KV groups.
        q = q.view(B, T, n_head, head_size)  # (B, T, nh_q, hs)
        k = k.view(B, T, n_query_groups, head_size)  # (B, T, n_query_groups, hs)
        v = v.view(B, T, n_query_groups, head_size)  # (B, T, n_query_groups, hs)

        # The tensors `query`, `key`, and `value` are now accurately structured: within each batch element (B), there are
        # multiple heads (nh), and within each head, there is a sequence of elements (T), each represented by a vector
        # of size `hs`.
        q = q.transpose(1, 2)  # (B, nh_q, T, hs)
        k = k.transpose(1, 2)  # (B, nh_k, T, hs)
        v = v.transpose(1, 2)  # (B, nh_v, T, hs)

        if self.config.norm_qk and self.config.norm_qk_type == "default":
            q = self.norm_q(q)
            k = self.norm_k(k)

        # Unlike standard positional embeddings rotary embeddings must be applied at every layer.
        if self.como_indexing is not None and p is not None:
            if (
                self.como_indexing.n_index_heads == n_head
                and n_query_groups != n_head
            ):
                if cache_pos is not None:
                    raise ValueError(
                        "CoMo gqa_index_mode='q_head' with KV-cache is not supported for GQA models; "
                        "use gqa_index_mode='kv_group'."
                    )
                q_per_kv = n_head // n_query_groups
                k = k.repeat_interleave(q_per_kv, dim=1)
                v = v.repeat_interleave(q_per_kv, dim=1)
            q, k, como_indices = self.como_indexing(q, k, p)
            self.last_como_indices = como_indices.detach() if record_como_stats else None
        else:
            q, k = self.pe.apply_rotary(q, k, cos, sin)

        # Apply kv-cache during inference.
        if cache_pos is not None:
            if not isinstance(self.kv_cache, KVCache):
                raise TypeError("You need to call `gpt.set_kv_cache()`")
            k, v = self.kv_cache(cache_pos, k, v)

            if self.apply_sliding_window_attention:
                actual_kv_len = k.size(2)
                if mask is not None and mask.size(-1) != actual_kv_len:
                    mask = mask[..., :actual_kv_len]

            if input_pos_maxp1 is not None:
                # Subselect along sequence dimension
                k = k[..., :input_pos_maxp1, :]
                v = v[..., :input_pos_maxp1, :]
            # k, v: (B, nh_k, input_pos_maxp1, hs)
            # If input_pos_maxp1 is None -> max_seq_length

        # Grouped queries: balance the number of heads across all three matrices.
        # NOTE: when CoMo masking is active, keep `k, v` unexpanded so CUDA FlexAttention can run
        # native GQA (`enable_gqa=True`, avoiding 3x-7x redundant K/V HBM traffic); SDPA/STE fallbacks
        # expand `k, v` inside `_como_masked_attention`.
        como_masking_active = self.como_masking is not None and p is not None
        if not como_masking_active and k.size(1) != n_head and (cache_pos is None or n_query_groups != 1):
            q_per_kv = n_head // n_query_groups
            k = k.repeat_interleave(q_per_kv, dim=1)  # (B, nh_q, T, hs)
            v = v.repeat_interleave(q_per_kv, dim=1)  # (B, nh_q, T, hs)

        if self.apply_sliding_window_attention:
            """
                  Global Window              Sliding window             Sliding window
                  attention mask      +            bias          =      attention mask
            ┌────────────────────────┐  ┌───────────────────────┐  ┌─────────────────────────┐
            │ True False False False │  │ True  True  True True │  │ True  False False False │
            │ True True  False False │  │ True  True  True True │  │ True  True  False False │
            │ True True  True  False │  │ False True  True True │  │ False True  True  False │
            │ True True  True  True  │  │ False False True True │  │ False False True  True  │
            └────────────────────────┘  └───────────────────────┘  └─────────────────────────┘
            """
            if input_pos is None:
                if mask is None:
                    mask = torch.ones(T, T, dtype=q.dtype, device=q.device).triu(diagonal=1)
                    mask.masked_fill_(mask.bool(), float("-inf"))
                    mask = mask.view(1, 1, *mask.shape)

                sliding_window_mask = torch.full((T, T), float("-inf"), dtype=q.dtype, device=q.device)
                for i in range(T):
                    window_start = max(0, i - self.config.sliding_window_size + 1)
                    sliding_window_mask[i, window_start : i + 1] = 0.0
                sliding_window_mask = sliding_window_mask.view(1, 1, T, T)
                mask = sliding_window_mask

        # Apply CoMo dynamic masking if enabled
        if self.como_masking is not None and p is not None:
            y = self._como_masked_attention(
                q,
                k,
                v,
                p=p,
                mask=mask,
                cache_pos=cache_pos,
                input_pos_maxp1=input_pos_maxp1,
                record_como_stats=record_como_stats,
            )
        else:
            # Efficient attention using Flash Attention CUDA kernels.
            # NOTE: efficient implementation is disabled if `mask` is not None or softcapping is enabled.
            # ↓ (B, nh, T, hs) @ (B, nh, T, hs).mT --> (B, nh, T, T) @ (B, nh, T, hs) --> (B, nh, T, hs)
            y = self.scaled_dot_product_attention(q, k, v, mask)

        # Re-assemble all head outputs side by side.
        y = y.reshape(B, T, head_size * n_head)

        # Output projection.
        return self.proj(y)  # (B, T, C)

    def _como_soft_mask_only(
        self,
        p: torch.Tensor,
        p_k: torch.Tensor,
        causal_bool: torch.Tensor,
        is_self_token: torch.Tensor,
        record_como_stats: bool,
        compute_dtype: torch.dtype,
        allow_compile: bool = True,
        is_standard_causal: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Checkpointable CoMoMasking soft log-bias generator returning `(log_bias, mean_ret)`."""
        assert self.como_masking is not None
        log_bias, _ = self.como_masking(
            p_q=p,
            p_k=p_k,
            causal_bool=causal_bool,
            is_self_token=is_self_token,
            record_stats=record_como_stats,
            compute_dtype=compute_dtype,
            allow_compile=allow_compile,
            is_standard_causal=is_standard_causal,
        )
        mean_ret = self.como_masking.last_mean_retention
        assert mean_ret is not None
        return log_bias, mean_ret

    def _como_masked_attention_core(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        p: torch.Tensor,
        p_k: torch.Tensor,
        mask: torch.Tensor | None,
        causal_bool: torch.Tensor,
        is_self_token: torch.Tensor,
        record_como_stats: bool,
        allow_compile: bool = True,
        is_standard_causal: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure attention + CoMo masking subgraph (checkpointable so O(T^2) buffers don't stack across layers)."""
        assert self.como_masking is not None
        if k.size(1) != q.size(1):
            q_per_kv = q.size(1) // k.size(1)
            k = k.repeat_interleave(q_per_kv, dim=1)
            v = v.repeat_interleave(q_per_kv, dim=1)

        como_mask, _ = self.como_masking(
            p_q=p,
            p_k=p_k,
            causal_bool=causal_bool,
            is_self_token=is_self_token,
            record_stats=record_como_stats,
            compute_dtype=q.dtype,
            allow_compile=allow_compile,
            is_standard_causal=is_standard_causal,
        )
        mean_ret = self.como_masking.last_mean_retention
        assert mean_ret is not None

        if como_mask.size(1) != q.size(1):
            como_mask = como_mask.repeat_interleave(q.size(1) // como_mask.size(1), dim=1)

        mode = self.como_masking.settings.mask_mode
        if mode == "hard":
            combined_bool = causal_bool & como_mask
            if mask is not None and mask.dtype != torch.bool:
                combined_mask = mask.masked_fill(~combined_bool, float("-inf"))
            else:
                combined_mask = combined_bool
            return self.scaled_dot_product_attention(q, k, v, combined_mask), mean_ret

        if mode == "soft":
            # `como_mask` is already additive `log_bias = logsigmoid((s - tau) / T)` with 0.0 on self-tokens
            if mask is not None and mask.dtype != torch.bool:
                attn_mask = (mask.float() + como_mask.float()).to(dtype=q.dtype)
            else:
                attn_mask = como_mask.masked_fill(~causal_bool, float("-inf")).to(dtype=q.dtype)
            return self.scaled_dot_product_attention(q, k, v, attn_mask), mean_ret

        # mode == "ste": post-softmax multiplicative STE gating
        # Exact mathematical equivalence to hard masking in forward pass with clean bounded backward gradients.
        scale = 1.0 / math.sqrt(self.config.attention_scores_scalar or self.config.head_size)
        scale = scale * self.mscale * self.mscale

        scores = (q @ k.mT) * scale
        if self.config.attention_logit_softcapping is not None:
            scores = do_softcapping(scores, self.config.attention_logit_softcapping)

        if mask is not None and mask.dtype != torch.bool:
            scores = scores + mask
        else:
            scores = scores.masked_fill(~causal_bool, float("-inf"))

        probs = F.softmax(scores, dim=-1, dtype=torch.float32)
        gated = probs * como_mask.float()
        probs = (gated / gated.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(dtype=q.dtype)
        y = probs @ v
        return y.transpose(1, 2), mean_ret

    def _como_masked_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        p: torch.Tensor,
        mask: torch.Tensor | None,
        cache_pos: torch.Tensor | None,
        input_pos_maxp1: int | None,
        record_como_stats: bool,
    ) -> torch.Tensor:
        """Executes CoMo bilinear positional masking and attention (FlexAttention soft, SDPA soft/hard, or STE)."""
        assert self.como_masking is not None
        B, _, T_q, _ = q.shape
        T_k = k.size(2)

        if cache_pos is not None:
            if not isinstance(self.p_cache, PCache):
                raise TypeError("You need to call `gpt.set_kv_cache()` before cached decoding with CoMo masking.")
            p_all = self.p_cache(cache_pos, p)
            if input_pos_maxp1 is not None:
                p_all = p_all[:, :input_pos_maxp1, :]
            p_k = p_all
        else:
            p_k = p

        # Build (or fetch cached) causal validity boolean mask and self-token indicator (k == n)
        if mask is None:
            causal_bool, is_self_token = get_cached_causal_self_masks(T_q, T_k, q.device)
        else:
            causal_bool = mask if mask.dtype == torch.bool else (mask > -1e4)
            if cache_pos is not None:
                key_pos = torch.arange(T_k, device=q.device)
                if cache_pos.dim() == 1:
                    q_pos = cache_pos.view(1, 1, T_q, 1)
                else:
                    q_pos = cache_pos.view(B, 1, T_q, 1)
                is_self_token = key_pos.view(1, 1, 1, T_k) == q_pos
            else:
                is_self_token = torch.eye(T_q, T_k, device=q.device, dtype=torch.bool).view(1, 1, T_q, T_k)

        is_standard_causal = (mask is None) and (T_q == T_k)
        settings = self.como_masking.settings
        # Fast CUDA FlexAttention path for annealed soft masking (no O(T^2) scores/probs in HBM,
        # skips upper causal triangle, uses native GQA on unexpanded k/v, and avoids double attention compute).
        if (
            settings.mask_mode == "soft"
            and settings.use_flex_attention
            and mask is None
            and q.is_cuda
            and self.config.attention_logit_softcapping is None
        ):
            if self.training and torch.is_grad_enabled() and settings.checkpoint_masking:
                log_bias, mean_ret = activation_checkpoint(
                    self._como_soft_mask_only,
                    p,
                    p_k,
                    causal_bool,
                    is_self_token,
                    record_como_stats,
                    q.dtype,
                    False,
                    is_standard_causal,
                    use_reentrant=False,
                )
                self.como_masking.last_mean_retention = mean_ret
            else:
                log_bias, _ = self._como_soft_mask_only(
                    p,
                    p_k,
                    causal_bool,
                    is_self_token,
                    record_como_stats,
                    q.dtype,
                    allow_compile=True,
                    is_standard_causal=is_standard_causal,
                )

            scale = 1.0 / math.sqrt(self.config.attention_scores_scalar or self.config.head_size)
            scale = scale * self.mscale * self.mscale
            y_flex = try_flex_soft_attention(q, k, v, log_bias, scale=scale)
            if y_flex is not None:
                return y_flex

            # Graceful runtime fallback to SDPA if FlexAttention is unavailable on this GPU/PyTorch build
            if k.size(1) != q.size(1):
                q_per_kv = q.size(1) // k.size(1)
                k = k.repeat_interleave(q_per_kv, dim=1)
                v = v.repeat_interleave(q_per_kv, dim=1)
            if log_bias.size(1) != q.size(1):
                log_bias = log_bias.repeat_interleave(q.size(1) // log_bias.size(1), dim=1)
            attn_mask = log_bias.masked_fill(~causal_bool, float("-inf")).to(dtype=q.dtype)
            return self.scaled_dot_product_attention(q, k, v, attn_mask)

        if self.training and torch.is_grad_enabled() and settings.checkpoint_masking:
            y, mean_ret = activation_checkpoint(
                self._como_masked_attention_core,
                q,
                k,
                v,
                p,
                p_k,
                mask,
                causal_bool,
                is_self_token,
                record_como_stats,
                False,
                is_standard_causal,
                use_reentrant=False,
            )
            self.como_masking.last_mean_retention = mean_ret
            return y

        y, _ = self._como_masked_attention_core(
            q,
            k,
            v,
            p,
            p_k,
            mask,
            causal_bool,
            is_self_token,
            record_como_stats,
            is_standard_causal=is_standard_causal,
        )
        return y

    def scaled_dot_product_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        scale = 1.0 / math.sqrt(self.config.attention_scores_scalar or self.config.head_size)
        scale = scale * self.mscale * self.mscale

        # with softcapping we cannot use SDPA
        if self.config.attention_logit_softcapping is not None:
            scores = q @ k.mT * scale
            scores = do_softcapping(scores, self.config.attention_logit_softcapping)
            if mask is None:
                mask = torch.ones(q.size(2), q.size(2), dtype=q.dtype, device=q.device).triu(diagonal=1)
                mask.masked_fill_(mask.bool(), torch.finfo(q.dtype).min)
            scores = scores + mask
            scores = F.softmax(scores, dim=-1, dtype=torch.float).to(dtype=q.dtype)
            y = scores @ v
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=0.0, scale=scale, is_causal=mask is None
            )
        return y.transpose(1, 2)

    def build_kv_cache(
        self,
        batch_size: int,
        max_seq_length: int,
        rope_cache_length: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> "KVCache":
        if self.apply_sliding_window_attention and self.config.sliding_window_size is not None:
            effective_cache_size = min(max_seq_length, self.config.sliding_window_size)
        else:
            effective_cache_size = max_seq_length

        v_shape = (batch_size, self.config.n_query_groups, effective_cache_size, self.config.head_size)

        if rope_cache_length is None:
            if self.config.rotary_percentage != 1.0:
                raise TypeError(
                    "Please pass the `rope_cache_length` parameter. "
                    "Use `rope_cache_length=model.rope_cache_length()` to extract it automatically."
                )
            k_shape = v_shape
        else:
            k_shape = (
                batch_size,
                self.config.n_query_groups,
                effective_cache_size,
                rope_cache_length + self.config.head_size - self.config.rope_n_elem,
            )

        return KVCache(
            k_shape,
            v_shape,
            device=device,
            dtype=dtype,
            is_sliding_window=self.apply_sliding_window_attention,
            sliding_window_size=self.config.sliding_window_size if self.apply_sliding_window_attention else None,
        )

    def _load_from_state_dict(self, state_dict: dict, prefix: str, *args: Any, **kwargs: Any) -> None:
        """For compatibility with legacy checkpoints."""

        for attr in ("weight", "bias"):
            legacy_key = f"{prefix}attn.{attr}"
            current_key = f"{prefix}qkv.{attr}"
            if legacy_key in state_dict:
                state_dict[current_key] = qkv_reassemble(state_dict.pop(legacy_key), self.config)

        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class MultiheadLatentAttention(nn.Module):
    def __init__(self, config: Config, block_idx: int, pe: BasePositionalEncoding | None = None) -> None:
        super().__init__()
        self.pe = pe if pe is not None else build_positional_encoding(config)

        self.q_a_proj = nn.Linear(config.n_embd, config.q_lora_rank, bias=config.attn_bias)
        self.q_a_norm = RMSNorm(config.q_lora_rank, eps=config.norm_eps)
        self.q_b_proj = nn.Linear(config.q_lora_rank, config.n_head * config.qk_head_dim, bias=config.bias)

        self.kv_a_proj_with_mqa = nn.Linear(
            config.n_embd, config.kv_lora_rank + config.qk_rope_head_dim, bias=config.attn_bias
        )
        self.kv_a_norm = RMSNorm(config.kv_lora_rank, eps=config.norm_eps)
        self.kv_b_proj = nn.Linear(
            config.kv_lora_rank,
            config.n_query_groups * (config.qk_nope_head_dim + config.v_head_dim),
            bias=config.bias,
        )

        # output projection
        self.proj = nn.Linear(config.n_head * config.v_head_dim, config.n_embd, bias=config.bias)
        # disabled by default
        self.kv_cache: KVCache | None = None

        if config.rope_adjustments is not None:
            mscale_all_dim = config.rope_adjustments.get("mscale_all_dim", None)
            scaling_factor = config.rope_adjustments.get("factor", None)
            if mscale_all_dim and scaling_factor:  # YaRN
                self.mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
            else:
                self.mscale = 1.0
        else:
            self.mscale = 1.0

        self.config = config
        self.block_idx = block_idx

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor | None = None,
        input_pos: torch.Tensor | None = None,
        input_pos_maxp1: int | torch.Tensor | tuple[int, ...] | list[int] | None = None,
        cache_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Notation:
        # - B          | batch size
        # - T          | time-step (sequence length)
        # - C          | model's embeddings size (n_embd)
        # - C*         | attentions's embeddings size
        # - hs         | head size
        # - nh_(q,k,v) | number of heads for query, key and value
        # - n_query_groups = nh_k = nh_v | number of query groups sharing key and value heads
        # alternative notation: num_kv_groups = n_query_groups
        if cache_pos is None:
            cache_pos = input_pos
        if cache_pos is not None and cache_pos.dim() >= 2 and cache_pos.shape[-1] == 1:
            cache_pos = cache_pos.squeeze(-1)
        if input_pos_maxp1 is not None and not isinstance(input_pos_maxp1, int):
            if isinstance(input_pos_maxp1, torch.Tensor):
                input_pos_maxp1 = (
                    int(input_pos_maxp1.item()) if input_pos_maxp1.numel() == 1 else int(input_pos_maxp1[0].item())
                )
            elif isinstance(input_pos_maxp1, (list, tuple)) and len(input_pos_maxp1) > 0:
                input_pos_maxp1 = int(input_pos_maxp1[0])

        B, T, C = x.size()  # batch size, sequence length, embedding dimensionality (n_embd)

        q = self.q_b_proj(self.q_a_norm(self.q_a_proj(x)))  # (B, T, n_head * qk_head_dim)
        q = q.view(B, T, -1, self.config.qk_head_dim)  # (B, T, n_head, qk_head_dim)
        q = q.transpose(1, 2)  # (B, n_head, T, qk_head_dim)
        q_pass, q_rot = torch.split(q, [self.config.qk_nope_head_dim, self.config.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(x)  # (B, T, kv_lora_rank + qk_rope_head_dim)
        k_pass, k_rot = torch.split(compressed_kv, [self.config.kv_lora_rank, self.config.qk_rope_head_dim], dim=-1)

        k_pass = self.kv_b_proj(self.kv_a_norm(k_pass))
        k_pass = k_pass.view(B, T, self.config.n_query_groups, -1)
        k_pass = k_pass.transpose(1, 2)

        k_pass, v = torch.split(k_pass, [self.config.qk_nope_head_dim, self.config.v_head_dim], dim=-1)
        k_rot = k_rot.view(B, 1, T, self.config.qk_rope_head_dim)  # (B, 1, T, qk_rope_head_dim)

        # Unlike standard positional embeddings rotary embeddings must be applied at every layer.
        if self.config.rope_interleave:
            q_roped = apply_rope_interleave(q_rot, cos, sin)
            k_roped = apply_rope_interleave(k_rot, cos, sin)
        else:
            q_roped = apply_rope(q_rot, cos, sin)
            k_roped = apply_rope(k_rot, cos, sin)
        k_roped = k_roped.expand(*k_pass.shape[:-1], -1)  # (B, n_head, T, qk_rope_head_dim)

        q = torch.cat((q_pass, q_roped), dim=-1)
        k = torch.cat((k_pass, k_roped), dim=-1)

        # Apply kv-cache during inference.
        if cache_pos is not None:
            if not isinstance(self.kv_cache, KVCache):
                raise TypeError("You need to call `gpt.set_kv_cache()`")
            k, v = self.kv_cache(cache_pos, k, v)
            if input_pos_maxp1 is not None:
                # Subselect along sequence dimension
                k = k[..., :input_pos_maxp1, :]
                v = v[..., :input_pos_maxp1, :]
            # k, v: (B, nh_k, input_pos_maxp1, hs)
            # If input_pos_maxp1 is None -> max_seq_length

        # Grouped queries: balance the number of heads across all three matrices.
        # NOTE: flash attention requires it in training mode.
        # Multi-query: this step can be skipped since there is only 1 head, allowing us to use broadcasting.
        if self.config.n_query_groups != self.config.n_head and (cache_pos is None or self.config.n_query_groups != 1):
            q_per_kv = self.config.n_head // self.config.n_query_groups
            k = k.repeat_interleave(q_per_kv, dim=1)  # (B, nh_q, T, hs)
            v = v.repeat_interleave(q_per_kv, dim=1)  # (B, nh_q, T, hs)

        # Efficient attention using Flash Attention CUDA kernels.
        # NOTE: efficient implementation is disabled if `mask` is not None or softcapping is enabled.
        # ↓ (B, nh, T, hs) @ (B, nh, T, hs).mT --> (B, nh, T, T) @ (B, nh, T, hs) --> (B, nh, T, hs)
        y = self.scaled_dot_product_attention(q, k, v, mask)

        # Re-assemble all head outputs side by side.
        y = y.reshape(B, T, self.config.n_head * self.config.v_head_dim)

        # Output projection.
        return self.proj(y)  # (B, T, C)

    def scaled_dot_product_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        scale = 1.0 / math.sqrt(self.config.attention_scores_scalar or self.config.qk_head_dim)
        scale = scale * self.mscale * self.mscale

        # with softcapping we cannot use SDPA
        if self.config.attention_logit_softcapping is not None:
            scores = q @ k.mT * scale
            scores = do_softcapping(scores, self.config.attention_logit_softcapping)
            if mask is None:
                mask = torch.ones(q.size(2), q.size(2), dtype=q.dtype, device=q.device).triu(diagonal=1)
                mask.masked_fill_(mask.bool(), torch.finfo(q.dtype).min)
            scores = scores + mask
            scores = F.softmax(scores, dim=-1, dtype=torch.float).to(dtype=q.dtype)
            y = scores @ v
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=0.0, scale=scale, is_causal=mask is None
            )
        return y.transpose(1, 2)

    def build_kv_cache(
        self,
        batch_size: int,
        max_seq_length: int,
        rope_cache_length: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> "KVCache":
        v_shape = (batch_size, self.config.n_head, max_seq_length, self.config.v_head_dim)
        k_shape = (batch_size, self.config.n_head, max_seq_length, self.config.qk_head_dim)

        if rope_cache_length is not None:
            print("Warning: `rope_cache_length` has no effect on MultiheadLatentAttention!")
        if self.config.rotary_percentage != 1.0:
            print("Warning: `rotary_percentage` has no effect on MultiheadLatentAttention!")

        return KVCache(k_shape, v_shape, device=device, dtype=dtype)


class GptNeoxMLP(nn.Module):
    def __init__(self, config: Config, intermediate_size: int | None = None) -> None:
        super().__init__()
        self.intermediate_size = intermediate_size or config.intermediate_size
        self.fc = nn.Linear(config.n_embd, self.intermediate_size, bias=config.bias)
        self.proj = nn.Linear(self.intermediate_size, config.n_embd, bias=config.bias)
        self.config = config

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x = F.gelu(x, approximate=self.config.gelu_approximate)
        return self.proj(x)


class LLaMAMLP(nn.Module):
    def __init__(self, config: Config, intermediate_size: int | None = None) -> None:
        super().__init__()
        self.intermediate_size = intermediate_size or config.intermediate_size
        self.fc_1 = nn.Linear(config.n_embd, self.intermediate_size, bias=config.bias)
        self.fc_2 = nn.Linear(config.n_embd, self.intermediate_size, bias=config.bias)
        self.proj = nn.Linear(self.intermediate_size, config.n_embd, bias=config.bias)
        self.config = config

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fc_1 = self.fc_1(x)
        x_fc_2 = self.fc_2(x)
        x = F.silu(x_fc_1) * x_fc_2
        return self.proj(x)


class GemmaMLP(LLaMAMLP):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fc_1 = self.fc_1(x)
        x_fc_2 = self.fc_2(x)
        x = F.gelu(x_fc_1, approximate=self.config.gelu_approximate) * x_fc_2
        return self.proj(x)


class LLaMAMoE(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.gate = (
            nn.Linear(config.n_embd, config.n_expert, bias=False)
            if not config.n_expert_groups
            else GroupedTopkRouter(config)
        )
        self.experts = nn.ModuleList(
            LLaMAMLP(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.n_expert)
        )
        if config.n_shared_expert:
            self.shared_experts = LLaMAMLP(
                config, intermediate_size=config.moe_intermediate_size * config.n_shared_expert
            )
        self.config = config

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Derived from: https://github.com/mistralai/mistral-src/blob/b46d6/moe_one_file_ref.py#L203-L219
        See also figure 1 in https://arxiv.org/abs/2211.15841
        """
        B, T, C = x.size()  # batch size, sequence length, embedding dimensionality (n_embd)
        residual_x = x.clone()
        x = x.view(-1, C)  # (B*T, C)
        if not self.config.n_expert_groups:
            router = self.gate(x)  # (B*T, n_expert)
            probs, indices = torch.topk(router, self.config.n_expert_per_token)  # (B*T, n_expert_per_token)
            probs = probs.softmax(dim=1, dtype=torch.float).to(dtype=x.dtype)
        else:
            probs, indices = self.gate(x)
        if self.config.routed_scaling_factor != 1.0:
            probs = probs * self.config.routed_scaling_factor
        masks = indices.unsqueeze(-1) == torch.arange(self.config.n_expert, device=x.device)
        masks = masks.permute(2, 0, 1)  # (n_expert, B*T, n_expert_per_token)
        y = torch.zeros_like(x)  # (B*T, C)
        for mask, expert in zip(masks, self.experts):
            token_idx, expert_idx = torch.where(mask)
            y[token_idx] += probs[token_idx, expert_idx, None] * expert(x[token_idx])

        y = y.view(B, T, C)
        if self.config.n_shared_expert:
            y = y + self.shared_experts(residual_x)
        return y


class GroupedTopkRouter(nn.Module):
    """
    Derived from: https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v3/modeling_deepseek_v3.py.
    DeepseekV3TopkRouter class.
    """

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.weight = nn.Parameter(torch.empty(config.n_expert, config.n_embd))
        self.register_buffer("e_score_correction_bias", torch.zeros(config.n_expert))

    @torch.no_grad()
    def get_topk_indices(self, scores: torch.Tensor) -> torch.Tensor:
        scores_for_choice = scores.view(-1, self.config.n_expert) + self.e_score_correction_bias.unsqueeze(0)
        group_scores = (
            scores_for_choice.view(-1, self.config.n_expert_groups, self.config.n_expert // self.config.n_expert_groups)
            .topk(self.config.n_topk_scores_per_group, dim=-1)[0]  # Top k scores for each group
            .sum(dim=-1)
        )

        group_idx = torch.topk(group_scores, k=self.config.n_topk_groups, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(-1, self.config.n_expert_groups, self.config.n_expert // self.config.n_expert_groups)
            .reshape(-1, self.config.n_expert)
        )
        scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), 0.0)
        topk_indices = torch.topk(scores_for_choice, k=self.config.n_expert_per_token, dim=-1, sorted=False)[1]
        return topk_indices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        router_logits = F.linear(x.type(torch.float32), self.weight.type(torch.float32))
        scores = router_logits.sigmoid()
        topk_indices = self.get_topk_indices(scores)
        topk_weights = scores.gather(1, topk_indices)
        if self.config.norm_topk_prob:
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights /= denominator
        return topk_weights, topk_indices


def batched_index_select(t, dim, idx):
    """index_select for batched index and unbatched t"""
    if idx.dim() == 1:
        return torch.index_select(t, dim, idx)

    *batch_shape, idx_size = idx.shape
    res = torch.index_select(t, dim, idx.reshape(-1))  # flat index
    # split out single batch idx
    res = res.view(*t.shape[:dim], -1, idx_size, *t.shape[dim + 1 :])
    if dim > 0:
        # move batch dim to front, this is np.rollaxis(res, dim, 0) for tensors
        dims = [dim] + list(range(res.dim()))
        del dims[dim + 1]
        res = res.permute(dims)
    # unflatten batch dims
    res = res.view(*batch_shape, *res.shape[1:])
    return res


def batched_index_copy_(t, dim, idx, val):
    """Index copy for batched t, idx, val"""

    if t.device.type == "mps":
        # Normalize negative dimensions
        if dim < 0:
            dim = t.dim() + dim
        if idx.dim() == 1:
            idx_shape = [1] * val.dim()
            idx_shape[dim] = -1
            idx_expanded = idx.view(*idx_shape)
            idx_expanded = idx_expanded.expand_as(val)
            t.scatter_(dim, idx_expanded, val)
            return t

        elif idx.dim() == 2:
            assert dim != 0, "Cannot index the batch dimension"
            batch_size = idx.size(0)
            idx_size = idx.size(1)
            assert batch_size == t.size(0) == val.size(0)

            idx_shape = [batch_size] + [1] * (val.dim() - 1)
            idx_shape[dim] = idx_size
            idx_expanded = idx.view(*idx_shape)
            idx_expanded = idx_expanded.expand_as(val)

            t.scatter_(dim, idx_expanded, val)
            return t
        else:
            raise NotImplementedError(f"idx.dim() == {idx.dim()} not supported")

    else:
        if idx.dim() == 1:
            return t.index_copy_(dim, idx, val)

        assert idx.dim() == 2, f"multiple batch dims not yet {idx.shape=}"
        assert dim != 0, f"cannot index batch dim {dim=}"
        batch_size, idx_size = idx.shape
        assert batch_size == t.size(0)
        assert batch_size == val.size(0)

        # if we can view the batch and indexed dimensions together, we could
        # do index trickery. This is, sadly, not the case for kvcache so we
        # fall back to for loop
        for i in range(batch_size):
            unbatched_dim = dim if dim < 0 else dim - 1
            t[i].index_copy_(unbatched_dim, idx[i], val[i])
        return t


def do_softcapping(x: torch.Tensor, thresh: float) -> torch.Tensor:
    return torch.tanh(x / thresh) * thresh


class KVCache(nn.Module):
    """
    Buffers `k`, `v` have shape
    `(batch_size, n_query_groups, max_seq_length, head_size)`.
    """

    def __init__(
        self,
        k_shape: tuple[int, int, int, int],
        v_shape: tuple[int, int, int, int],
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        is_sliding_window: bool = False,
        sliding_window_size: int | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer("k", torch.zeros(k_shape, device=device, dtype=dtype), persistent=False)
        self.register_buffer("v", torch.zeros(v_shape, device=device, dtype=dtype), persistent=False)
        self.is_sliding_window = is_sliding_window
        self.sliding_window_size = sliding_window_size
        self.max_cache_len = k_shape[2]

    def forward(self, input_pos: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Writes new values `k` and `v` into the cache at the positions specified
        by `input_pos` along the sequence dimension (`max_seq_length`). The batch
        size of `k` and `v` (`bs`) must be smaller or equal to `KVCache` batch
        size. Returns the full buffers, adjusted to the batch size `bs`.

        Args:
            input_pos: Position index, `(bs, T)` or `(T,)`
            k: New values, `(bs, n_query_groups, T, head_size)`
            v: New values, `(bs, n_query_groups, T, head_size)`

        Returns:
            k_full, v_full, `(bs, n_query_groups, max_seq_length, head_size)`

        """
        # move the buffer to the activation dtype for when AMP is used
        if self.k.dtype != k.dtype:
            self.k = self.k.to(k.dtype)
        if self.v.dtype != v.dtype:
            self.v = self.v.to(v.dtype)
        # update the cache
        bs = k.size(0)
        if self.is_sliding_window:
            # Circular buffer for sliding window
            prefill_len = input_pos.shape[-1]
            if prefill_len > self.max_cache_len:
                raise ValueError(
                    f"Prefill length ({prefill_len}) exceeds the sliding window size ({self.max_cache_len}). "
                    f"This causes the ring-buffer KV cache to overwrite entries, but the attention mask is not "
                    f"rebuilt to reflect the true positions, which silently violates causality. "
                    f"Please use chunked prefill with chunk size <= {self.max_cache_len} to avoid this issue."
                )
            cache_positions = input_pos % self.max_cache_len
            k = batched_index_copy_(self.k[:bs, ...], -2, cache_positions, k)
            v = batched_index_copy_(self.v[:bs, ...], -2, cache_positions, v)

            max_pos = input_pos.max().item()
            if max_pos < self.max_cache_len:
                k = k[:, :, : max_pos + 1, :]
                v = v[:, :, : max_pos + 1, :]
        else:
            # Standard KV cache (global attention)
            k = batched_index_copy_(self.k[:bs, ...], -2, input_pos, k)
            v = batched_index_copy_(self.v[:bs, ...], -2, input_pos, v)

        return k, v

    def reset_parameters(self) -> None:
        torch.nn.init.zeros_(self.k)
        torch.nn.init.zeros_(self.v)


def build_mask_cache(max_seq_length: int, device: torch.device | None = None) -> torch.Tensor:
    ones = torch.ones((max_seq_length, max_seq_length), device=device, dtype=torch.bool)
    return torch.tril(ones).unsqueeze(0).unsqueeze(0)


class RMSNorm(torch.nn.Module):
    """Root Mean Square Layer Normalization.

    Derived from https://github.com/bzhangGo/rmsnorm/blob/master/rmsnorm_torch.py. BSD 3-Clause License:
    https://github.com/bzhangGo/rmsnorm/blob/master/LICENSE.
    """

    def __init__(self, size: int, dim: int = -1, eps: float = 1e-6, add_unit_offset: bool = False) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(size))
        self.eps = eps
        self.dim = dim
        self.add_unit_offset = add_unit_offset

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        # NOTE: the original RMSNorm paper implementation is not equivalent
        norm_x = torch.mean(x * x, dim=self.dim, keepdim=True)
        x_normed = x * torch.rsqrt(norm_x + self.eps)
        weight = (1 + self.weight) if self.add_unit_offset else self.weight
        return (x_normed * weight.float()).to(dtype=dtype)

    def reset_parameters(self) -> None:
        torch.nn.init.ones_(self.weight)
