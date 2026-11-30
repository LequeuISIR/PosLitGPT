# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.

"""CoMo (Context Modulation) positional encoding and dynamic context routing modules.

Implements the four core CoMo components:
1. CoMoAPEmbedding: Low-frequency rotary Absolute Position (AP) embeddings from a single learned p_init.
2. CoMoIndexing: Head-wise linear projection from p_k to continuous absolute coordinates + differentiable RoPE.
3. CoMoMasking: Head-wise bilinear interaction score + learned per-head threshold tau^h with STE / soft / hard modes.
4. CoMoFFN: Residual semantic-position SwiGLU feed-forward network updating p_k^{l+1} = p_k^l + SwiGLU(p_k^l, s_k^l).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing_extensions import Self

from litgpt.pe.como_kernels import fused_soft_mask_ops
from litgpt.pe.rope import StandardRoPE, yarn_get_mscale


class _CoMoFP32Module(nn.Module):
    """Base mixin keeping lightweight CoMo parameters and buffers in float32.

    Prevents `bf16-true` / `fp16-true` casts (e.g., via `fabric.setup_module`) from
    quantizing low-frequency AP/OLS coordinates or AdamW updates on CoMo weights,
    while allowing device moves (`.to("cuda")`, `to_empty`) to pass through unchanged.
    """

    def _apply(self, fn: Any, recurse: bool = True) -> Self:
        def _keep_fp32(t: torch.Tensor) -> torch.Tensor:
            if t.device.type != "meta" and t.is_floating_point() and t.dtype == torch.float32:
                # Probe device/dtype effect without ever rounding `t` through bfloat16/float16
                probe = fn(t.new_empty(0))
                if isinstance(probe, torch.Tensor) and probe.dtype in (torch.bfloat16, torch.float16):
                    if probe.device == t.device:
                        return t
                    return t.to(device=probe.device, dtype=torch.float32)
            out = fn(t)
            if (
                isinstance(out, torch.Tensor)
                and out.is_floating_point()
                and out.dtype in (torch.bfloat16, torch.float16)
            ):
                return out.to(dtype=torch.float32)
            return out

        return super()._apply(_keep_fp32, recurse=recurse)


@dataclass
class CoMoSettings:
    """Configuration container for CoMo parsed from `config.pe_config`."""

    d_pos: int = 64
    d_proj: int = 512
    share_ffn: bool = False
    enable_indexing: bool = True
    enable_masking: bool = False
    enable_ffn: bool = True
    rope_base: float = 10000.0
    orig_max_pos: int = 2048
    alpha_cutoff: float = 1.0
    beta_cutoff: float = 32.0
    yarn_scale: float = 1.0
    yarn_rescale_index: bool = False
    mask_mode: Literal["soft", "ste", "hard"] = "soft"
    mask_temperature: float = 0.1
    tau_init: float = 0.0
    gqa_index_mode: Literal["kv_group", "q_head"] = "kv_group"
    gqa_mask_mode: Literal["kv_group", "q_head"] = "kv_group"
    train_p_init: bool = False
    ffn_residual_scale: float | None = None
    checkpoint_masking: bool = True
    use_flex_attention: bool = True
    auto_yarn: bool = True

    def __post_init__(self) -> None:
        if self.d_pos <= 0 or self.d_pos % 2 != 0:
            raise ValueError(f"CoMo d_pos must be a positive even integer, got {self.d_pos}.")
        if self.d_proj <= 0:
            raise ValueError(f"CoMo d_proj must be positive, got {self.d_proj}.")
        if self.mask_mode not in ("soft", "ste", "hard"):
            raise ValueError(f"CoMo mask_mode must be 'soft', 'ste', or 'hard', got {self.mask_mode!r}.")
        if self.gqa_index_mode not in ("kv_group", "q_head"):
            raise ValueError(f"CoMo gqa_index_mode must be 'kv_group' or 'q_head', got {self.gqa_index_mode!r}.")
        if self.gqa_mask_mode not in ("kv_group", "q_head"):
            raise ValueError(f"CoMo gqa_mask_mode must be 'kv_group' or 'q_head', got {self.gqa_mask_mode!r}.")

    @classmethod
    def from_config(cls, config: Any) -> CoMoSettings:
        raw = getattr(config, "pe_config", None) or {}
        if isinstance(raw, cls):
            return raw
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        # Default orig_max_pos to config.block_size if not explicitly provided
        if "orig_max_pos" not in filtered and getattr(config, "block_size", None) is not None:
            filtered["orig_max_pos"] = int(config.block_size)
        return cls(**filtered)


def compute_base_rope_inv_freq(config: Any, device: torch.device | None = None) -> tuple[torch.Tensor, float]:
    """Computes the base model's RoPE inverse frequencies (theta) and attention_scaling.

    Matches `litgpt.pe.rope.build_rope_cache` exactly so continuous-index CoMo RoPE
    reproduces StandardRoPE to machine precision when i_k == k.
    """
    n_elem = config.rope_n_elem
    base = config.rope_base
    theta = 1.0 / (base ** (torch.arange(0, n_elem, 2, device=device).float() / n_elem))
    attention_scaling = 1.0

    extra_config = getattr(config, "rope_adjustments", None)
    if extra_config is not None:
        factor = extra_config["factor"]
        if "beta_fast" in extra_config or "beta_slow" in extra_config:
            beta_fast = extra_config["beta_fast"]
            beta_slow = extra_config["beta_slow"]
            original_max_seq_len = extra_config["original_max_seq_len"]

            mscale = extra_config.get("mscale")
            mscale_all_dim = extra_config.get("mscale_all_dim")
            if mscale and mscale_all_dim:
                attention_scaling = yarn_get_mscale(factor, mscale) / yarn_get_mscale(factor, mscale_all_dim)
            elif mscale_all_dim:
                attention_scaling = yarn_get_mscale(factor, mscale_all_dim)
            elif mscale:
                attention_scaling = yarn_get_mscale(factor, mscale)

            pos_freqs = base ** (torch.arange(0, n_elem, 2, device=device).float() / n_elem)
            theta_extrapolation = 1.0 / pos_freqs
            theta_interpolation = 1.0 / (factor * pos_freqs)

            def find_correction_dim(num_rotations: float, dim: int, base_val: float, max_pos: int) -> float:
                return (dim * math.log(max_pos / (num_rotations * 2 * math.pi))) / (2 * math.log(base_val))

            low_dim = find_correction_dim(beta_fast, n_elem, base, original_max_seq_len)
            high_dim = find_correction_dim(beta_slow, n_elem, base, original_max_seq_len)

            if extra_config.get("truncate", True):
                low_dim = math.floor(low_dim)
                high_dim = math.ceil(high_dim)

            low_dim = max(low_dim, 0)
            high_dim = min(high_dim, n_elem // 2 - 1)

            dim_range = torch.arange(n_elem // 2, device=device, dtype=torch.float32)
            if low_dim == high_dim:
                high_dim += 0.001

            ramp_func = torch.clamp((dim_range - low_dim) / (high_dim - low_dim), 0.0, 1.0)
            theta = theta_interpolation * (1.0 - ramp_func) + theta_extrapolation * ramp_func
        elif "original_max_seq_len" in extra_config:
            orig_context_len = extra_config["original_max_seq_len"]
            low_freq_factor = extra_config["low_freq_factor"]
            high_freq_factor = extra_config["high_freq_factor"]

            wavelen = 2.0 * torch.pi / theta
            ratio = orig_context_len / wavelen
            smooth_factor = torch.clamp((ratio - low_freq_factor) / (high_freq_factor - low_freq_factor), 0.0, 1.0)
            theta = (1.0 - smooth_factor) * (theta / factor) + smooth_factor * theta
        else:
            theta = theta / factor

    return theta, attention_scaling


def apply_rope_4d(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleave: bool = False,
) -> torch.Tensor:
    """Applies per-head 4D RoPE `(B, nh, T, rope_n_elem)` to `x` of shape `(B, nh, T, rope_n_elem)`."""
    if interleave:
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        rotated = torch.stack((-x_odd, x_even), dim=-1).flatten(-2)
    else:
        half = x.size(-1) // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        rotated = torch.cat((-x2, x1), dim=-1)

    roped = (x * cos) + (rotated * sin)
    return roped.to(dtype=x.dtype)


class CoMoAPEmbedding(_CoMoFP32Module):
    """Absolute Position (AP) embeddings generated via low-frequency RoPE on a residual seed `p_init`.

    p_init = p_init_base + delta_p_init
    p_k^(0) = RoPE_low(k) * p_init

    Storing the initial unit-norm seed `p_init_base` as a frozen persistent buffer and learning
    only the zero-initialized residual `delta_p_init` ensures AdamW weight decay regularizes
    `p_init` back toward its OLS-calibrated anchor `p_init_base` rather than shrinking `||p_init||`
    toward zero. Only frequency pairs with r = orig_max_pos / wavelength < alpha_cutoff are rotated.
    Kept in float32 so low-frequency OLS coordinate readout never suffers bf16 quantization loss.
    """

    ap_inv_freq: torch.Tensor
    ap_inv_freq_train: torch.Tensor
    p_init_base: torch.Tensor

    def __init__(self, settings: CoMoSettings) -> None:
        super().__init__()
        self.settings = settings
        self.d_pos = settings.d_pos

        p_init_base = torch.randn(1, settings.d_pos, dtype=torch.float32)
        p_init_base = F.normalize(p_init_base, dim=-1)
        self.register_buffer("p_init_base", p_init_base, persistent=True)
        self.delta_p_init = nn.Parameter(
            torch.zeros(1, settings.d_pos, dtype=torch.float32),
            requires_grad=settings.train_p_init,
        )

        inv_freq_train = self._build_ap_inv_freq(use_yarn=False, device=self.delta_p_init.device)
        inv_freq_active = self._build_ap_inv_freq(
            use_yarn=(settings.yarn_scale > 1.0), device=self.delta_p_init.device
        )
        self.register_buffer("ap_inv_freq_train", inv_freq_train, persistent=False)
        self.register_buffer("ap_inv_freq", inv_freq_active, persistent=False)

    @property
    def p_init(self) -> torch.Tensor:
        """Effective seed vector `p_init = p_init_base + delta_p_init` in float32."""
        return (
            self.p_init_base.to(device=self.delta_p_init.device, dtype=torch.float32)
            + self.delta_p_init.float()
        )

    @torch.no_grad()
    def reset_p_init(self, reinit_base: bool = False) -> None:
        """Zeroes `delta_p_init` and optionally resamples unit-norm `p_init_base`."""
        if self.delta_p_init.device.type == "meta":
            return
        if reinit_base:
            new_base = torch.randn_like(self.p_init_base, dtype=torch.float32)
            self.p_init_base.copy_(F.normalize(new_base, dim=-1))
        self.delta_p_init.zero_()

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # Backward compatibility: allow loading legacy checkpoints that saved `*.p_init`
        legacy_key = prefix + "p_init"
        base_key = prefix + "p_init_base"
        delta_key = prefix + "delta_p_init"
        if legacy_key in state_dict and delta_key not in state_dict:
            legacy_p = state_dict.pop(legacy_key)
            state_dict[base_key] = legacy_p
            state_dict[delta_key] = torch.zeros_like(legacy_p)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _build_ap_inv_freq(self, use_yarn: bool, device: torch.device | None) -> torch.Tensor:
        s = self.settings
        # Compute on CPU in float32 so meta-device init and Fabric bf16/cuda contexts never sync or fail
        dim_indices = torch.arange(0, s.d_pos, 2, device="cpu", dtype=torch.float32)
        inv_freq = 1.0 / (s.rope_base ** (dim_indices / s.d_pos))

        wavelengths = 2.0 * math.pi / inv_freq
        r = s.orig_max_pos / wavelengths

        if use_yarn and s.yarn_scale > 1.0:
            gamma = torch.clamp((r - s.alpha_cutoff) / max(s.beta_cutoff - s.alpha_cutoff, 1e-6), 0.0, 1.0)
            inv_freq = (1.0 - gamma) * (inv_freq / s.yarn_scale) + gamma * inv_freq

        freq_mask = (r < s.alpha_cutoff).float()
        # Safety fallback: if orig_max_pos is very large relative to rope_base so no pair has r < alpha,
        # keep at least the lowest-frequency pair active so positions remain distinguishable.
        if freq_mask.sum() == 0:
            freq_mask[-1] = 1.0
        out = inv_freq * freq_mask
        target_device = device if device is not None else self.p_init.device
        return out.to(device=target_device)

    def reset_inv_freq(self, device: torch.device | None = None) -> None:
        """Rebuilds non-persistent AP frequency buffers on `device` (safe after `to_empty`)."""
        target_device = device if device is not None else self.p_init.device
        inv_freq_train = self._build_ap_inv_freq(use_yarn=False, device=target_device)
        inv_freq_active = self._build_ap_inv_freq(use_yarn=(self.settings.yarn_scale > 1.0), device=target_device)
        self.register_buffer("ap_inv_freq_train", inv_freq_train, persistent=False)
        self.register_buffer("ap_inv_freq", inv_freq_active, persistent=False)

    def set_yarn_scale(self, yarn_scale: float) -> None:
        """Updates YaRN extrapolation scale dynamically (e.g., for inference beyond orig_max_pos)."""
        self.settings.yarn_scale = float(yarn_scale)
        inv_freq = self._build_ap_inv_freq(use_yarn=(yarn_scale > 1.0), device=self.p_init.device)
        self.register_buffer("ap_inv_freq", inv_freq, persistent=False)

    def _rotate(self, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
        """Rotates `p_init` at given positions `(T,)` or `(B, T)` using `inv_freq` in float32."""
        p_init_f = self.p_init.float()  # (1, d_pos)
        x1 = p_init_f[..., 0::2]  # (1, d_pos // 2)
        x2 = p_init_f[..., 1::2]  # (1, d_pos // 2)

        pos_f = positions.float()
        inv_freq_f = inv_freq.to(device=pos_f.device, dtype=torch.float32)
        if pos_f.dim() == 1:
            freqs = torch.outer(pos_f, inv_freq_f)  # (T, d_pos // 2)
            cos_vals = torch.cos(freqs)
            sin_vals = torch.sin(freqs)
            r1 = x1 * cos_vals - x2 * sin_vals
            r2 = x1 * sin_vals + x2 * cos_vals
            out = torch.stack((r1, r2), dim=-1).flatten(-2).unsqueeze(0)  # (1, T, d_pos)
        elif pos_f.dim() == 2:
            freqs = pos_f.unsqueeze(-1) * inv_freq_f.view(1, 1, -1)  # (B, T, d_pos // 2)
            cos_vals = torch.cos(freqs)
            sin_vals = torch.sin(freqs)
            r1 = x1.unsqueeze(0) * cos_vals - x2.unsqueeze(0) * sin_vals
            r2 = x1.unsqueeze(0) * sin_vals + x2.unsqueeze(0) * cos_vals
            out = torch.stack((r1, r2), dim=-1).flatten(-2)  # (B, T, d_pos)
        else:
            raise ValueError(f"positions must be 1D or 2D, got shape {positions.shape}")

        return out

    def forward(self, positions: torch.Tensor, batch_size: int | None = None) -> torch.Tensor:
        """Returns initial AP embeddings p^(0) of shape `(B, T, d_pos)` in float32."""
        out = self._rotate(positions, self.ap_inv_freq)
        if batch_size is not None and out.size(0) == 1 and batch_size > 1:
            out = out.expand(batch_size, -1, -1).contiguous()
        return out

    @torch.no_grad()
    def compute_ols_init_weights(self) -> torch.Tensor:
        """Solves closed-form normalized OLS: P_train @ W_init ≈ [0, 1, ..., L_train - 1] / L_train.

        Normalizing the target by `orig_max_pos` keeps `||W_init|| = O(1)` so AdamW updates are
        well-conditioned across heads. Runs in float64 on CPU (< 2ms) to prevent float32
        singular-value truncation on ill-conditioned low-frequency sinusoids, then casts to float32.
        """
        if self.p_init.device.type == "meta":
            return torch.zeros(self.d_pos, device=self.p_init.device, dtype=torch.float32)

        orig_max_pos = self.settings.orig_max_pos
        pos_cpu = torch.arange(0, orig_max_pos, device="cpu", dtype=torch.float64)
        target_norm = pos_cpu / float(orig_max_pos)
        p_init_cpu = self.p_init_base.detach().to(device="cpu", dtype=torch.float64)
        inv_freq_cpu = self.ap_inv_freq_train.detach().to(device="cpu", dtype=torch.float64)

        freqs = torch.outer(pos_cpu, inv_freq_cpu)
        cos_vals = torch.cos(freqs)
        sin_vals = torch.sin(freqs)
        x1 = p_init_cpu[..., 0::2]
        x2 = p_init_cpu[..., 1::2]
        p_train = torch.stack((x1 * cos_vals - x2 * sin_vals, x1 * sin_vals + x2 * cos_vals), dim=-1).flatten(-2)

        ols_res = torch.linalg.lstsq(p_train, target_norm.unsqueeze(-1), driver="gelsd")
        w_init = ols_res.solution.squeeze(-1)  # (d_pos,)
        return w_init.to(device=self.p_init.device, dtype=torch.float32)


class PCache(_CoMoFP32Module):
    """Lightweight per-layer positional state cache `(B, max_seq_length, d_pos)` in float32."""

    p: torch.Tensor

    def __init__(
        self,
        batch_size: int,
        max_seq_length: int,
        d_pos: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "p",
            torch.zeros((batch_size, max_seq_length, d_pos), device=device, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, input_pos: torch.Tensor, p_cur: torch.Tensor) -> torch.Tensor:
        """Writes `p_cur` at `input_pos` along sequence dim and returns the full cache slice for batch size."""
        p_cur_f = p_cur.to(dtype=self.p.dtype)
        bs = p_cur_f.size(0)
        buf = self.p[:bs]
        if input_pos.dim() == 1:
            buf.index_copy_(1, input_pos, p_cur_f)
        elif input_pos.dim() == 2:
            for i in range(bs):
                buf[i].index_copy_(0, input_pos[i], p_cur_f[i])
        else:
            raise ValueError(f"PCache input_pos must be 1D or 2D, got shape {input_pos.shape}")
        return buf

    def reset_parameters(self) -> None:
        torch.nn.init.zeros_(self.p)


class CoMoIndexing(_CoMoFP32Module):
    """Head-wise residual linear indexing module + differentiable continuous-position RoPE.

    indexing^h(p_k) = orig_max_pos * ((W_ols + delta_W^h) @ p_k)

    Storing the closed-form normalized OLS anchor `w_ols` as a frozen buffer and learning only
    the zero-initialized residual `delta_w` keeps parameter magnitudes O(1) and ensures AdamW
    weight decay regularizes idle/retrieval heads back toward exact linear RoPE (`W_ols`)
    rather than toward zero. Supports both MHA and GQA (`gqa_index_mode="kv_group"`).
    """

    base_inv_freq: torch.Tensor
    w_ols: torch.Tensor

    def __init__(self, config: Any, settings: CoMoSettings) -> None:
        super().__init__()
        self.config = config
        self.settings = settings
        self.d_pos = settings.d_pos
        self.n_head = config.n_head
        self.n_query_groups = config.n_query_groups
        self.rope_n_elem = config.rope_n_elem
        self.rope_interleave = config.rope_interleave
        self.condense_ratio = config.rope_condense_ratio

        if settings.gqa_index_mode == "kv_group":
            self.n_index_heads = self.n_query_groups
        else:
            self.n_index_heads = self.n_head

        self.register_buffer(
            "w_ols",
            torch.zeros(self.n_index_heads, self.d_pos, dtype=torch.float32),
            persistent=True,
        )
        self.delta_w = nn.Parameter(torch.zeros(self.n_index_heads, self.d_pos, dtype=torch.float32))

        theta, attn_scaling = compute_base_rope_inv_freq(config, device=self.delta_w.device)
        self.register_buffer("base_inv_freq", theta, persistent=False)
        self.attention_scaling = attn_scaling

    @property
    def weight(self) -> torch.Tensor:
        """Effective normalized indexing projection `W_ind = w_ols + delta_w`."""
        return self.w_ols.to(device=self.delta_w.device, dtype=torch.float32) + self.delta_w.float()

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # Backward compatibility: allow loading pre-residual checkpoints that saved `*.weight`
        legacy_key = prefix + "weight"
        delta_key = prefix + "delta_w"
        ols_key = prefix + "w_ols"
        if legacy_key in state_dict and delta_key not in state_dict:
            legacy_w = state_dict.pop(legacy_key)
            state_dict[ols_key] = torch.zeros_like(legacy_w)
            state_dict[delta_key] = legacy_w
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def reset_inv_freq(self, device: torch.device | None = None) -> None:
        """Rebuilds non-persistent `base_inv_freq` on `device` (safe after `to_empty`)."""
        target_device = device if device is not None else self.delta_w.device
        theta, attn_scaling = compute_base_rope_inv_freq(self.config, device=target_device)
        self.register_buffer("base_inv_freq", theta, persistent=False)
        self.attention_scaling = attn_scaling

    @torch.no_grad()
    def init_from_ols(self, w_init: torch.Tensor) -> None:
        """Initializes the frozen OLS anchor `w_ols` and zeroes the learnable residual `delta_w`."""
        if self.delta_w.device.type == "meta":
            return
        w = w_init.to(device=self.delta_w.device, dtype=torch.float32)
        self.w_ols.copy_(w.unsqueeze(0).expand_as(self.w_ols))
        self.delta_w.zero_()

    def compute_indices(self, p: torch.Tensor) -> torch.Tensor:
        """Projects `p` `(B, T, d_pos)` to continuous coordinates `(B, n_index_heads, T)` in IEEE float32.

        Uses explicit elementwise multiply + float32 sum rather than `einsum`/`matmul` so A100/H100
        TF32 Tensor Cores (`torch.set_float32_matmul_precision("high")`) and `torch.autocast` can
        never truncate mantissa bits or diverge between prefill (GEMM) and 1-token KV decode (GEMV).
        """
        effective_w = self.w_ols.to(device=p.device, dtype=torch.float32) + self.delta_w.float()
        indices_norm = (p.float().unsqueeze(1) * effective_w.unsqueeze(0).unsqueeze(2)).sum(dim=-1, dtype=torch.float32)
        indices = indices_norm * float(self.settings.orig_max_pos)
        if self.settings.yarn_rescale_index and self.settings.yarn_scale > 1.0:
            indices = indices * self.settings.yarn_scale
        return indices

    def _cos_sin_from_indices(
        self, indices: torch.Tensor, target_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Computes differentiable cos and sin of shape `(B, nh, T, rope_n_elem)`."""
        pos = indices.float() / self.condense_ratio
        inv_freq = self.base_inv_freq.to(device=pos.device, dtype=torch.float32)
        freqs = pos.unsqueeze(-1) * inv_freq.view(1, 1, 1, -1)
        idx_theta = torch.cat((freqs, freqs), dim=-1)
        if idx_theta.shape[-1] > self.rope_n_elem > 1:
            idx_theta = idx_theta[..., : self.rope_n_elem]
        cos = (torch.cos(idx_theta) * self.attention_scaling).to(dtype=target_dtype)
        sin = (torch.sin(idx_theta) * self.attention_scaling).to(dtype=target_dtype)
        return cos, sin

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        p: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes dynamic indices and applies differentiable continuous RoPE to `q` and `k`.

        Args:
            q: `(B, n_head, T, head_size)`
            k: `(B, n_query_groups, T, head_size)` (or `n_head` if expanded)
            p: `(B, T, d_pos)`

        Returns:
            `(q_roped, k_roped, indices)` where `indices` has shape `(B, n_index_heads, T)`.
        """
        indices = self.compute_indices(p)  # (B, n_index_heads, T)

        if self.n_index_heads == self.n_query_groups and self.n_query_groups != self.n_head:
            q_per_kv = self.n_head // self.n_query_groups
            indices_k = indices
            indices_q = indices.repeat_interleave(q_per_kv, dim=1)
        else:
            indices_q = indices
            indices_k = indices

        cos_q, sin_q = self._cos_sin_from_indices(indices_q, q.dtype)
        if indices_k is indices_q:
            cos_k, sin_k = cos_q, sin_q
        else:
            cos_k, sin_k = self._cos_sin_from_indices(indices_k, k.dtype)

        n_elem = self.rope_n_elem
        q_rot, q_pass = q[..., :n_elem], q[..., n_elem:]
        k_rot, k_pass = k[..., :n_elem], k[..., n_elem:]

        q_roped = apply_rope_4d(q_rot, cos_q, sin_q, interleave=self.rope_interleave)
        k_roped = apply_rope_4d(k_rot, cos_k, sin_k, interleave=self.rope_interleave)

        q_out = torch.cat((q_roped, q_pass), dim=-1)
        k_out = torch.cat((k_roped, k_pass), dim=-1)
        return q_out, k_out, indices


# ---------------------------------------------------------------------------
# Compiled Masking & FlexAttention Fast Paths (CUDA) with Safe Eager Fallback
# ---------------------------------------------------------------------------

_CAUSAL_SELF_MASK_CACHE: dict[tuple[int, int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
_CAUSAL_BLOCK_MASK_CACHE: dict[tuple[int, int, torch.device], Any] = {}
_FLEX_BIAS_FN_CACHE: dict[int, Any] = {}
_FLEX_RUNTIME_AVAILABLE: bool | None = None


def get_cached_causal_self_masks(
    t_q: int,
    t_k: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns cached `(causal_bool, is_self_token)` of shape `(1, 1, T_q, T_k)` on `device`."""
    key = (t_q, t_k, device)
    cached = _CAUSAL_SELF_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    causal_bool = torch.tril(torch.ones((t_q, t_k), device=device, dtype=torch.bool)).view(1, 1, t_q, t_k)
    is_self_token = torch.eye(t_q, t_k, device=device, dtype=torch.bool).view(1, 1, t_q, t_k)
    if len(_CAUSAL_SELF_MASK_CACHE) > 32:
        _CAUSAL_SELF_MASK_CACHE.clear()
    _CAUSAL_SELF_MASK_CACHE[key] = (causal_bool, is_self_token)
    return causal_bool, is_self_token


def _soft_mask_ops_eager(
    raw_logits: torch.Tensor,
    tau_eff: torch.Tensor,
    inv_temp: torch.Tensor,
    causal_bool: torch.Tensor,
    is_self_token: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes `(log_bias, mean_ret, hard_ret)` in a single fusable elementwise subgraph.

    Uses `F.logsigmoid((s - tau) / T)` instead of `log(sigmoid(...).clamp_min(1e-6))` so
    gradients never saturate to zero even when temperature `T` anneals down to `0.02`.
    """
    s = torch.sigmoid(raw_logits)
    tau_d = tau_eff.to(dtype=s.dtype)
    z = (s - tau_d) * inv_temp.to(dtype=s.dtype)
    log_bias = F.logsigmoid(z).masked_fill(is_self_token, 0.0)

    valid_non_self = causal_bool & (~is_self_token)
    batch_mult = s.size(0) // valid_non_self.size(0)
    denom = valid_non_self.sum(dim=(0, 2, 3), dtype=torch.float32) * float(batch_mult)
    safe_denom = denom.clamp_min(1.0)
    has_valid = (denom > 0).expand(s.size(1))

    soft_m = torch.sigmoid(z)
    mean_ret = soft_m.masked_fill(~valid_non_self, 0.0).sum(dim=(0, 2, 3), dtype=torch.float32) / safe_denom
    mean_ret = torch.where(has_valid, mean_ret, torch.zeros_like(mean_ret))

    with torch.no_grad():
        hard_raw = (s > tau_d) & valid_non_self
        hard_ret = hard_raw.sum(dim=(0, 2, 3), dtype=torch.float32) / safe_denom
        hard_ret = torch.where(has_valid, hard_ret, torch.ones_like(hard_ret))

    return log_bias, mean_ret, hard_ret


def _causal_mask_mod(b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor) -> torch.Tensor:
    return q_idx >= kv_idx


def _get_flex_bias_fn(mask_head_div: int) -> Any:
    fn = _FLEX_BIAS_FN_CACHE.get(mask_head_div)
    if fn is not None:
        return fn

    from torch.nn.attention.flex_attention import flex_attention as raw_flex_attention

    if mask_head_div == 1:

        def _impl(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            log_bias: torch.Tensor,
            block_mask: Any,
            scale: float,
        ) -> torch.Tensor:
            def score_mod(
                score: torch.Tensor,
                b: torch.Tensor,
                h: torch.Tensor,
                q_idx: torch.Tensor,
                kv_idx: torch.Tensor,
            ) -> torch.Tensor:
                return score + log_bias[b, h, q_idx, kv_idx].to(score.dtype)

            return raw_flex_attention(
                q,
                k,
                v,
                score_mod=score_mod,
                block_mask=block_mask,
                scale=scale,
                enable_gqa=(q.size(1) != k.size(1)),
            )

    else:

        def _impl(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            log_bias: torch.Tensor,
            block_mask: Any,
            scale: float,
        ) -> torch.Tensor:
            def score_mod(
                score: torch.Tensor,
                b: torch.Tensor,
                h: torch.Tensor,
                q_idx: torch.Tensor,
                kv_idx: torch.Tensor,
            ) -> torch.Tensor:
                return score + log_bias[b, h // mask_head_div, q_idx, kv_idx].to(score.dtype)

            return raw_flex_attention(
                q,
                k,
                v,
                score_mod=score_mod,
                block_mask=block_mask,
                scale=scale,
                enable_gqa=(q.size(1) != k.size(1)),
            )

    compiled = torch.compile(_impl)
    _FLEX_BIAS_FN_CACHE[mask_head_div] = compiled
    return compiled


def try_flex_soft_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_bias: torch.Tensor,
    scale: float,
) -> torch.Tensor | None:
    """Executes compiled CUDA FlexAttention with causal block skipping and differentiable `log_bias`.

    Returns `(B, T_q, n_head, head_size)` (matching `scaled_dot_product_attention` layout) on success,
    or `None` when FlexAttention is unavailable/unsupported so the caller seamlessly falls back to SDPA.
    """
    global _FLEX_RUNTIME_AVAILABLE
    if _FLEX_RUNTIME_AVAILABLE is False:
        return None
    if not q.is_cuda or q.size(2) < 16 or k.size(2) < 16:
        return None
    head_dim = q.size(-1)
    if head_dim < 16 or (head_dim & (head_dim - 1)) != 0:
        return None
    if q.size(1) % log_bias.size(1) != 0:
        return None

    try:
        from torch.nn.attention.flex_attention import create_block_mask

        t_q, t_k = q.size(2), k.size(2)
        key = (t_q, t_k, q.device)
        block_mask = _CAUSAL_BLOCK_MASK_CACHE.get(key)
        if block_mask is None:
            block_mask = create_block_mask(
                _causal_mask_mod,
                B=None,
                H=None,
                Q_LEN=t_q,
                KV_LEN=t_k,
                device=q.device,
                _compile=False,
            )
            if len(_CAUSAL_BLOCK_MASK_CACHE) > 16:
                _CAUSAL_BLOCK_MASK_CACHE.clear()
            _CAUSAL_BLOCK_MASK_CACHE[key] = block_mask

        mask_head_div = q.size(1) // log_bias.size(1)
        flex_fn = _get_flex_bias_fn(mask_head_div)
        y = flex_fn(q, k, v, log_bias, block_mask, scale)
        if _FLEX_RUNTIME_AVAILABLE is None:
            print(
                f"CoMo: compiled CUDA FlexAttention active "
                f"(enable_gqa={q.size(1) != k.size(1)}, q_heads={q.size(1)}, "
                f"kv_heads={k.size(1)}, mask_heads={log_bias.size(1)})"
            )
        _FLEX_RUNTIME_AVAILABLE = True
        return y.transpose(1, 2)
    except Exception as exc:
        _FLEX_RUNTIME_AVAILABLE = False
        warnings.warn(
            f"CoMo: FlexAttention unavailable or failed to compile ({exc}); "
            "falling back to standard scaled_dot_product_attention."
        )
        return None


class CoMoMasking(_CoMoFP32Module):
    """Head-wise (or KV-group-wise) bilinear positional masking module with learned thresholds `tau^h`.

    s_{kn}^h = sigmoid(p_n^T @ W_mask^h @ p_k) in (0, 1)
    tau^h = sigmoid(4.0 * tau_logit^h) in (0, 1)  (smooth parameterization with non-zero grad everywhere)
    Masked out when s_{kn}^h < tau^h (always keeping the self-token k == n).
    """

    TAU_LOGIT_SCALE: float = 4.0

    def __init__(self, n_mask_heads: int, settings: CoMoSettings) -> None:
        super().__init__()
        self.n_head = n_mask_heads
        self.n_mask_heads = n_mask_heads
        self.settings = settings
        self.d_pos = settings.d_pos

        self.W_mask = nn.Parameter(torch.empty(n_mask_heads, self.d_pos, self.d_pos, dtype=torch.float32))
        self.tau_logit = nn.Parameter(torch.empty(n_mask_heads, dtype=torch.float32))
        self.reset_como_parameters()

        # Runtime state updated each forward pass for auxiliary loss & diagnostics
        self.last_mean_retention: torch.Tensor | None = None
        self.last_hard_retention: torch.Tensor | None = None
        self.last_mask_probs: torch.Tensor | None = None

    def effective_tau(self) -> torch.Tensor:
        """Returns smooth per-head thresholds strictly in `(0, 1)` with non-zero gradients everywhere."""
        return torch.sigmoid(self.TAU_LOGIT_SCALE * self.tau_logit.float())

    @property
    def tau(self) -> torch.Tensor:
        """Read-only view of effective thresholds in `(0, 1)` for diagnostics and backward compatibility."""
        return self.effective_tau()

    @torch.no_grad()
    def reset_como_parameters(self) -> None:
        if self.W_mask.device.type == "meta":
            return
        nn.init.normal_(self.W_mask, mean=0.0, std=0.02 / math.sqrt(self.d_pos))
        # Clamp initial target into [0.02, 0.98] so tau_init=0.0 starts at 0.02 (100% Step-0 retention,
        # strictly non-zero gradient on step 1, and < 1.0 logit unit from 0.50).
        tau_target = min(max(float(self.settings.tau_init), 0.02), 0.98)
        init_logit = math.log(tau_target / (1.0 - tau_target)) / self.TAU_LOGIT_SCALE
        nn.init.constant_(self.tau_logit, init_logit)

    def forward(
        self,
        p_q: torch.Tensor,
        p_k: torch.Tensor,
        causal_bool: torch.Tensor,
        is_self_token: torch.Tensor,
        record_stats: bool = False,
        compute_dtype: torch.dtype | None = None,
        allow_compile: bool = True,
        is_standard_causal: bool = True,
        compute_hard_ret: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Computes bilinear interaction scores and masking tensor.

        Args:
            p_q: Query positional states `(B, T_q, d_pos)`.
            p_k: Key positional states `(B, T_k, d_pos)`.
            causal_bool: Boolean causal validity mask `(1 or B, 1, T_q, T_k)` (`True` = allowed).
            is_self_token: Boolean mask `(1 or B, 1, T_q, T_k)` marking `k == n`.
            record_stats: If True, caches detached `s_{kn}` probabilities for diagnostics.
            compute_dtype: Optional dtype (e.g., `q.dtype` = `bfloat16` on CUDA) for fast Tensor Core
                `pw @ p_k^T` matmul and 2x smaller `(B, n_mask_heads, T_q, T_k)` bias buffers.

        Returns:
            `(mask_tensor, s_probs)`:
                - In `"soft"` mode: `mask_tensor` is additive `log_bias = logsigmoid((s - tau) / T)`
                  in `(-inf, 0]` with `0.0` on self-tokens (ready for FlexAttention / SDPA).
                - In `"ste"` mode: `mask_tensor` is STE binary `m_ste` in `{0, 1}` with soft gradient.
                - In `"hard"` mode: `mask_tensor` is boolean `(s > tau) | is_self_token`.
        """
        mode = self.settings.mask_mode
        tau_eff = self.effective_tau().view(1, self.n_mask_heads, 1, 1)
        temp = max(float(self.settings.mask_temperature), 1e-4)

        # Two-step bilinear matmul: (B, T_q, d) x (hm, d, d) -> (B, hm, T_q, d) @ (B, 1, d, T_k)
        p_q_f = p_q.float()
        p_k_f = p_k.float()
        pw = torch.einsum("bqd,hde->bhqe", p_q_f, self.W_mask.float())

        if mode == "soft":
            mat_dtype = compute_dtype if (compute_dtype is not None and p_q.is_cuda) else torch.float32
            raw_logits = torch.matmul(
                pw.to(dtype=mat_dtype), p_k_f.to(dtype=mat_dtype).unsqueeze(1).transpose(-2, -1)
            )
            log_bias, mean_ret, hard_ret = fused_soft_mask_ops(
                raw_logits,
                tau_eff,
                1.0 / temp,
                causal_bool,
                is_self_token,
                is_standard_causal=is_standard_causal,
                compute_hard_ret=(compute_hard_ret or record_stats),
            )
            self.last_mean_retention = mean_ret
            self.last_hard_retention = hard_ret
            if record_stats:
                s_det = torch.sigmoid(raw_logits.detach().float())
                self.last_mask_probs = s_det
                return log_bias, s_det
            self.last_mask_probs = None
            return log_bias, None

        # Exact float32 path for "ste" and "hard" modes
        raw_logits = torch.matmul(pw, p_k_f.unsqueeze(1).transpose(-2, -1))
        s = torch.sigmoid(raw_logits)
        soft_m = torch.sigmoid((s - tau_eff) / temp)

        valid_non_self = causal_bool & (~is_self_token)
        batch_mult = soft_m.size(0) // valid_non_self.size(0)
        denom = valid_non_self.sum(dim=(0, 2, 3), dtype=torch.float32) * float(batch_mult)
        safe_denom = denom.clamp_min(1.0)
        has_valid = (denom > 0).expand(self.n_mask_heads)
        mean_ret = soft_m.masked_fill(~valid_non_self, 0.0).sum(dim=(0, 2, 3)) / safe_denom
        self.last_mean_retention = torch.where(has_valid, mean_ret, torch.zeros_like(mean_ret))
        with torch.no_grad():
            hard_raw = (s > tau_eff) & valid_non_self
            hard_ret = hard_raw.sum(dim=(0, 2, 3), dtype=torch.float32) / safe_denom
            self.last_hard_retention = torch.where(has_valid, hard_ret, torch.ones_like(hard_ret))

        if record_stats:
            self.last_mask_probs = s.detach()
        else:
            self.last_mask_probs = None

        if mode == "hard":
            keep_mask = (s > tau_eff) | is_self_token
            return keep_mask, s

        # mode == "ste": exact 0/1 forward with smooth sigmoid backward
        soft_m_safe = soft_m.masked_fill(is_self_token, 1.0)
        hard_m = ((s > tau_eff) | is_self_token).to(soft_m.dtype)
        m_ste = hard_m + soft_m_safe - soft_m_safe.detach()
        return m_ste, s


class CoMoFFN(_CoMoFP32Module):
    """Residual Semantic-Position SwiGLU feed-forward network with Pre-RMSNorm and residual scaling.

    p_k^{l+1} = p_k^l + eff_scale * W_down (Swish(W_gate [RMSNorm(p_k^l); RMSNorm(s_k^l)]) * W_up [...])

    where `eff_scale = residual_scale / yarn_scale` when `yarn_rescale_index=True` and `yarn_scale > 1.0`
    (else `residual_scale`). Dividing by `yarn_scale` keeps `CoMoFFN`'s semantic index shifts strictly
    1x scale-invariant when `CoMoIndexing` rescales projected coordinates by `yarn_scale` during
    length extrapolation.
    Zero-initializing W_down guarantees p_k^{l+1} == p_k^l == p_k^(0) at step 0 across all layers.
    """

    def __init__(
        self,
        d_pos: int,
        d_sem: int,
        d_proj: int,
        residual_scale: float = 1.0,
        yarn_scale: float = 1.0,
        yarn_rescale_index: bool = False,
    ) -> None:
        super().__init__()
        self.d_pos = d_pos
        self.d_sem = d_sem
        self.d_proj = d_proj
        self.residual_scale = float(residual_scale)
        self.yarn_scale = float(yarn_scale)
        self.yarn_rescale_index = bool(yarn_rescale_index)

        self.norm_p = nn.RMSNorm(d_pos, eps=1e-6, dtype=torch.float32)
        self.norm_s = nn.RMSNorm(d_sem, eps=1e-6, dtype=torch.float32)
        in_dim = d_pos + d_sem
        self.w_gate = nn.Linear(in_dim, d_proj, bias=False, dtype=torch.float32)
        self.w_up = nn.Linear(in_dim, d_proj, bias=False, dtype=torch.float32)
        self.w_down = nn.Linear(d_proj, d_pos, bias=False, dtype=torch.float32)
        self.reset_como_parameters()

    @torch.no_grad()
    def reset_como_parameters(self) -> None:
        if self.w_down.weight.device.type == "meta":
            return
        nn.init.ones_(self.norm_p.weight)
        nn.init.ones_(self.norm_s.weight)
        nn.init.normal_(self.w_gate.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_up.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.w_down.weight)

    def forward(self, p: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """Updates positional representations `p` `(B, T, d_pos)` in float32 using semantic states `s`."""
        p_f = p.float()
        s_f = s.float()
        ps = torch.cat((self.norm_p(p_f), self.norm_s(s_f)), dim=-1)
        delta = self.w_down(F.silu(self.w_gate(ps)) * self.w_up(ps))
        eff_scale = (
            self.residual_scale / self.yarn_scale
            if (self.yarn_rescale_index and self.yarn_scale > 1.0)
            else self.residual_scale
        )
        return p_f + eff_scale * delta


class CoMoPositionalEncoding(StandardRoPE):
    """Root positional encoding wrapper for CoMo inside `PosLitGPT`.

    Inherits from `StandardRoPE` so existing LitGPT utilities (`cos`/`sin` cache,
    `rope_cache_length()`, fallback standard RoPE when `enable_indexing=False`) work seamlessly,
    while hosting `CoMoSettings` and `CoMoAPEmbedding`.
    """

    def __init__(self, config: Any, is_root: bool = True) -> None:
        super().__init__(config)
        self.como_settings = CoMoSettings.from_config(config)
        self.is_root = is_root
        self.ap_embedding: CoMoAPEmbedding | None = CoMoAPEmbedding(self.como_settings) if is_root else None

    def embed_positions(
        self,
        positions: torch.Tensor | None,
        seq_len: int,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Generates initial AP embeddings p^(0) of shape `(B, T, d_pos)`."""
        assert self.ap_embedding is not None, "embed_positions must be called on the root CoMoPositionalEncoding."
        if positions is None:
            pos = torch.arange(seq_len, device=device, dtype=torch.long)
        else:
            pos = positions
            if pos.dim() >= 2 and pos.shape[-1] == 1:
                pos = pos.squeeze(-1)
        return self.ap_embedding(pos, batch_size=batch_size)


# ---------------------------------------------------------------------------
# Utility Helpers for Training & Runtime Control
# ---------------------------------------------------------------------------

COMO_PARAM_SUBSTRINGS = ("ap_embedding", "como_indexing", "como_masking", "como_ffn")


def is_como_param_name(name: str) -> bool:
    """Returns True if a state_dict / parameter name belongs to CoMo modules."""
    return any(tag in name for tag in COMO_PARAM_SUBSTRINGS)


def mark_only_como_as_trainable(model: nn.Module) -> None:
    """Freezes all pretrained base parameters and leaves only trainable CoMo parameters active.

    Respects `como_settings.train_p_init` (False by default so `p_init` remains a fixed unit seed).
    """
    como_settings = getattr(getattr(model, "pe", None), "como_settings", None)
    train_p_init = bool(getattr(como_settings, "train_p_init", False))
    for name, param in model.named_parameters():
        if "ap_embedding.delta_p_init" in name or "ap_embedding.p_init" in name:
            param.requires_grad = train_p_init
        else:
            param.requires_grad = is_como_param_name(name)


def como_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extracts a CPU state_dict containing only CoMo parameters (compact checkpoint)."""
    out: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        if is_como_param_name(name):
            out[name] = tensor.detach().cpu()
    return out


def set_como_mask_mode(model: nn.Module, mode: Literal["soft", "ste", "hard"]) -> None:
    """Updates `mask_mode` across all CoMo modules in `model`."""
    if mode not in ("soft", "ste", "hard"):
        raise ValueError(f"Invalid CoMo mask_mode: {mode!r}")
    for module in model.modules():
        if isinstance(module, CoMoMasking):
            module.settings.mask_mode = mode
        elif isinstance(module, CoMoPositionalEncoding):
            module.como_settings.mask_mode = mode


def set_como_mask_temperature(model: nn.Module, temperature: float) -> None:
    """Updates STE/soft sigmoid temperature across all CoMo masking modules in `model`."""
    for module in model.modules():
        if isinstance(module, CoMoMasking):
            module.settings.mask_temperature = float(temperature)
        elif isinstance(module, CoMoPositionalEncoding):
            module.como_settings.mask_temperature = float(temperature)


def set_como_yarn(
    model: nn.Module,
    yarn_scale: float,
    rescale_index: bool | None = None,
) -> None:
    """Updates YaRN extrapolation scale and `yarn_rescale_index` across all CoMo modules."""
    scale_f = float(yarn_scale)
    for module in model.modules():
        if isinstance(module, CoMoAPEmbedding):
            module.set_yarn_scale(scale_f)
        elif isinstance(module, CoMoIndexing):
            module.settings.yarn_scale = scale_f
            if rescale_index is not None:
                module.settings.yarn_rescale_index = bool(rescale_index)
        elif isinstance(module, CoMoFFN):
            module.yarn_scale = scale_f
            if rescale_index is not None:
                module.yarn_rescale_index = bool(rescale_index)
        elif isinstance(module, CoMoPositionalEncoding):
            module.como_settings.yarn_scale = scale_f
            if rescale_index is not None:
                module.como_settings.yarn_rescale_index = bool(rescale_index)


def auto_configure_como_yarn(model: nn.Module, seq_len: int) -> None:
    """Automatically configures CoMo YaRN extrapolation when `seq_len > orig_max_pos`.

    Prevents Fourier OLS wrap-around during generation/evaluation beyond the training context
    length by setting `yarn_scale = seq_len / orig_max_pos` with `rescale_index=True`, and
    restoring `(1.0, False)` when `seq_len <= orig_max_pos`. No-op for non-CoMo models or
    when `como_settings.auto_yarn` is False.
    """
    raw = model._forward_module if hasattr(model, "_forward_module") else model
    pe = getattr(raw, "pe", None)
    if not isinstance(pe, CoMoPositionalEncoding):
        return
    settings = pe.como_settings
    if not settings.auto_yarn:
        return

    orig_max_pos = max(1, int(settings.orig_max_pos))
    target_scale = max(1.0, float(seq_len) / float(orig_max_pos))
    target_rescale = target_scale > 1.0
    if abs(settings.yarn_scale - target_scale) > 1e-6 or settings.yarn_rescale_index != target_rescale:
        set_como_yarn(raw, yarn_scale=target_scale, rescale_index=target_rescale)
