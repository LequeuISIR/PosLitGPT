# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.

"""Fused Triton and analytical-autograd kernels for CoMo dynamic soft masking.

Replaces ~15 unfused eager elementwise/reduction PyTorch operations on `(B, H, T, T)` tensors
with a single fused forward pass and a single fused backward pass:
  - Saves ONLY `(raw_logits, tau_eff)` between forward and backward (~1.5 GiB across 24 layers
    for Qwen2.5 `kv_group=2, B=4, T=2048` in bf16).
  - Skips upper-triangle HBM reads (`k > q` in forward, `k >= q` in backward).
  - Uses per-row register accumulation (zero `tl.atomic_add` contention, deterministic reductions).
  - Works seamlessly both with and without `torch.utils.checkpoint(..., use_reentrant=False)`
    without invoking `torch.compile` / Dynamo.
  - Automatically falls back to the exact same analytical PyTorch autograd math on CPU or when
    Triton is unavailable / non-standard masks (`T_q != T_k`) are passed.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
import torch.nn.functional as F

_TRITON_AVAILABLE: bool = False
_TRITON_RUNTIME_FAILED: bool = False
_TRITON_LOGGED: bool = False

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


if _TRITON_AVAILABLE:

    @triton.jit
    def _soft_mask_fwd_kernel(
        raw_logits_ptr,
        tau_ptr,
        log_bias_ptr,
        row_soft_sum_ptr,
        row_hard_sum_ptr,
        inv_temp,
        H,
        T,
        COMPUTE_HARD_RET: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        q_idx = tl.program_id(0)
        bh_idx = tl.program_id(1)
        h_idx = bh_idx % H

        row_base = (bh_idx.to(tl.int64) * T + q_idx.to(tl.int64)) * T
        tau = tl.load(tau_ptr + h_idx).to(tl.float32)

        acc_soft = 0.0
        acc_hard = 0.0
        zero_vec = tl.zeros((BLOCK_K,), dtype=log_bias_ptr.dtype.element_ty)

        for k_start in range(0, T, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            in_bounds = k_offs < T
            if k_start >= q_idx:
                tl.store(log_bias_ptr + row_base + k_offs, zero_vec, mask=in_bounds)
            else:
                is_causal_non_self = (k_offs < q_idx) & in_bounds
                x = tl.load(raw_logits_ptr + row_base + k_offs, mask=is_causal_non_self, other=0.0).to(tl.float32)
                s = tl.sigmoid(x)
                z = (s - tau) * inv_temp
                # Overflow-free logsigmoid(z) = min(0, z) - log(1 + exp(-|z|))
                log_sig = tl.where(z >= 0.0, 0.0, z) - tl.log(1.0 + tl.exp(-tl.abs(z)))
                out_bias = tl.where(is_causal_non_self, log_sig, 0.0)
                tl.store(
                    log_bias_ptr + row_base + k_offs,
                    out_bias.to(log_bias_ptr.dtype.element_ty),
                    mask=in_bounds,
                )
                soft_m = tl.where(is_causal_non_self, tl.sigmoid(z), 0.0)
                acc_soft += tl.sum(soft_m, axis=0)
                if COMPUTE_HARD_RET:
                    hard_m = tl.where(is_causal_non_self & (s > tau), 1.0, 0.0)
                    acc_hard += tl.sum(hard_m, axis=0)

        row_out_idx = bh_idx.to(tl.int64) * T + q_idx.to(tl.int64)
        tl.store(row_soft_sum_ptr + row_out_idx, acc_soft)
        if COMPUTE_HARD_RET:
            tl.store(row_hard_sum_ptr + row_out_idx, acc_hard)

    @triton.jit
    def _soft_mask_bwd_kernel(
        raw_logits_ptr,
        tau_ptr,
        grad_bias_ptr,
        grad_ret_scaled_ptr,
        grad_raw_ptr,
        row_grad_tau_ptr,
        inv_temp,
        H,
        T,
        BLOCK_K: tl.constexpr,
    ):
        q_idx = tl.program_id(0)
        bh_idx = tl.program_id(1)
        h_idx = bh_idx % H

        row_base = (bh_idx.to(tl.int64) * T + q_idx.to(tl.int64)) * T
        tau = tl.load(tau_ptr + h_idx).to(tl.float32)
        g_ret_elem = tl.load(grad_ret_scaled_ptr + h_idx).to(tl.float32)

        acc_grad_tau = 0.0
        zero_vec = tl.zeros((BLOCK_K,), dtype=grad_raw_ptr.dtype.element_ty)

        for k_start in range(0, T, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            in_bounds = k_offs < T
            if k_start >= q_idx:
                tl.store(grad_raw_ptr + row_base + k_offs, zero_vec, mask=in_bounds)
            else:
                is_causal_non_self = (k_offs < q_idx) & in_bounds
                x = tl.load(raw_logits_ptr + row_base + k_offs, mask=is_causal_non_self, other=0.0).to(tl.float32)
                g_b = tl.load(grad_bias_ptr + row_base + k_offs, mask=is_causal_non_self, other=0.0).to(tl.float32)
                s = tl.sigmoid(x)
                z = (s - tau) * inv_temp
                sig_pos = tl.sigmoid(z)
                sig_neg = tl.sigmoid(-z)
                # d(logsigmoid(z))/dz = sigmoid(-z), d(sigmoid(z))/dz = sigmoid(z) * sigmoid(-z)
                g_z = g_b * sig_neg + g_ret_elem * (sig_pos * sig_neg)
                g_s = tl.where(is_causal_non_self, g_z * inv_temp, 0.0)
                g_x = g_s * (s * (1.0 - s))
                tl.store(
                    grad_raw_ptr + row_base + k_offs,
                    g_x.to(grad_raw_ptr.dtype.element_ty),
                    mask=in_bounds,
                )
                acc_grad_tau += -tl.sum(g_s, axis=0)

        row_out_idx = bh_idx.to(tl.int64) * T + q_idx.to(tl.int64)
        tl.store(row_grad_tau_ptr + row_out_idx, acc_grad_tau)


def _pytorch_soft_mask_fwd(
    raw_logits: torch.Tensor,
    tau_1d: torch.Tensor,
    inv_temp: float,
    valid_non_self: torch.Tensor,
    compute_hard_ret: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact analytical PyTorch forward pass (used on CPU or non-standard masks)."""
    x = raw_logits.float()
    tau_4d = tau_1d.view(1, -1, 1, 1)
    s = torch.sigmoid(x)
    z = (s - tau_4d) * inv_temp

    log_bias = F.logsigmoid(z).masked_fill(~valid_non_self, 0.0).to(dtype=raw_logits.dtype)

    batch_mult = x.size(0) // valid_non_self.size(0)
    denom = valid_non_self.sum(dim=(0, 2, 3), dtype=torch.float32) * float(batch_mult)
    safe_denom = denom.clamp_min(1.0)
    has_valid = (denom > 0).expand(x.size(1))

    soft_m = torch.sigmoid(z)
    mean_ret = soft_m.masked_fill(~valid_non_self, 0.0).sum(dim=(0, 2, 3), dtype=torch.float32) / safe_denom
    mean_ret = torch.where(has_valid, mean_ret, torch.zeros_like(mean_ret))

    if compute_hard_ret:
        hard_raw = (s > tau_4d) & valid_non_self
        hard_ret = hard_raw.sum(dim=(0, 2, 3), dtype=torch.float32) / safe_denom
        hard_ret = torch.where(has_valid, hard_ret, torch.ones_like(hard_ret))
    else:
        hard_ret = torch.ones_like(mean_ret)

    return log_bias, mean_ret, hard_ret


def _pytorch_soft_mask_bwd(
    raw_logits: torch.Tensor,
    tau_1d: torch.Tensor,
    grad_log_bias: torch.Tensor | None,
    grad_mean_ret: torch.Tensor | None,
    inv_temp: float,
    valid_non_self: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact analytical PyTorch backward pass matching `_soft_mask_bwd_kernel`."""
    x = raw_logits.float()
    tau_4d = tau_1d.view(1, -1, 1, 1)
    s = torch.sigmoid(x)
    z = (s - tau_4d) * inv_temp
    sig_pos = torch.sigmoid(z)
    sig_neg = torch.sigmoid(-z)

    g_b = grad_log_bias.float() if grad_log_bias is not None else torch.zeros_like(x)
    batch_mult = x.size(0) // valid_non_self.size(0)
    denom = valid_non_self.sum(dim=(0, 2, 3), dtype=torch.float32) * float(batch_mult)
    has_valid = (denom > 0).expand(x.size(1))
    safe_denom = denom.clamp_min(1.0)

    if grad_mean_ret is not None:
        g_ret_elem = torch.where(has_valid, grad_mean_ret.float() / safe_denom, torch.zeros_like(tau_1d))
        g_z = g_b * sig_neg + g_ret_elem.view(1, -1, 1, 1) * (sig_pos * sig_neg)
    else:
        g_z = g_b * sig_neg

    g_s = (g_z * inv_temp).masked_fill(~valid_non_self, 0.0)
    g_x = (g_s * (s * (1.0 - s))).to(dtype=raw_logits.dtype)
    g_tau = -g_s.sum(dim=(0, 2, 3), dtype=torch.float32)
    return g_x, g_tau


class _FusedSoftMaskFn(torch.autograd.Function):
    """Single-tensor-saved autograd op for CoMo soft masking with fused CUDA Triton kernels."""

    @staticmethod
    def forward(
        ctx: Any,
        raw_logits: torch.Tensor,
        tau_1d: torch.Tensor,
        inv_temp: float,
        causal_bool: torch.Tensor,
        is_self_token: torch.Tensor,
        is_standard_causal: bool,
        compute_hard_ret: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        global _TRITON_RUNTIME_FAILED, _TRITON_LOGGED

        raw_contig = raw_logits.contiguous()
        tau_f = tau_1d.detach().float().contiguous()
        B, H, T_q, T_k = raw_contig.shape

        use_triton = (
            _TRITON_AVAILABLE
            and not _TRITON_RUNTIME_FAILED
            and raw_contig.is_cuda
            and is_standard_causal
            and T_q == T_k
            and T_q >= 16
        )

        if use_triton:
            try:
                log_bias = torch.empty_like(raw_contig)
                row_soft_sum = torch.empty((B * H, T_q), device=raw_contig.device, dtype=torch.float32)
                row_hard_sum = (
                    torch.empty((B * H, T_q), device=raw_contig.device, dtype=torch.float32)
                    if compute_hard_ret
                    else row_soft_sum
                )
                block_k = 256 if T_q >= 256 else (128 if T_q >= 128 else 64)
                grid = (T_q, B * H)
                _soft_mask_fwd_kernel[grid](
                    raw_contig,
                    tau_f,
                    log_bias,
                    row_soft_sum,
                    row_hard_sum,
                    float(inv_temp),
                    H=H,
                    T=T_q,
                    COMPUTE_HARD_RET=compute_hard_ret,
                    BLOCK_K=block_k,
                )
                denom = float(B * T_q * (T_q - 1) // 2)
                if denom > 0.0:
                    mean_ret = row_soft_sum.view(B, H, T_q).sum(dim=(0, 2)) / denom
                    hard_ret = (
                        row_hard_sum.view(B, H, T_q).sum(dim=(0, 2)) / denom
                        if compute_hard_ret
                        else torch.ones_like(mean_ret)
                    )
                else:
                    mean_ret = torch.zeros(H, device=raw_contig.device, dtype=torch.float32)
                    hard_ret = torch.ones(H, device=raw_contig.device, dtype=torch.float32)

                if not _TRITON_LOGGED:
                    _TRITON_LOGGED = True
                    print(f"CoMo: fused Triton soft-mask kernel active (dtype={raw_contig.dtype}, BLOCK_K={block_k})")

                ctx.save_for_backward(raw_contig, tau_f)
                ctx.inv_temp = float(inv_temp)
                ctx.use_triton = True
                ctx.block_k = block_k
                ctx.valid_non_self = None
                ctx.mark_non_differentiable(hard_ret)
                return log_bias, mean_ret, hard_ret
            except Exception as exc:
                _TRITON_RUNTIME_FAILED = True
                warnings.warn(
                    f"CoMo: fused Triton soft-mask kernel failed ({exc}); falling back to PyTorch analytical op."
                )

        valid_non_self = causal_bool & (~is_self_token)
        log_bias, mean_ret, hard_ret = _pytorch_soft_mask_fwd(
            raw_contig, tau_f, float(inv_temp), valid_non_self, compute_hard_ret
        )
        ctx.save_for_backward(raw_contig, tau_f)
        ctx.inv_temp = float(inv_temp)
        ctx.use_triton = False
        ctx.block_k = 0
        ctx.valid_non_self = valid_non_self
        ctx.mark_non_differentiable(hard_ret)
        return log_bias, mean_ret, hard_ret

    @staticmethod
    def backward(
        ctx: Any,
        grad_log_bias: torch.Tensor | None,
        grad_mean_ret: torch.Tensor | None,
        _grad_hard_ret: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        raw_contig, tau_f = ctx.saved_tensors
        B, H, T_q, _ = raw_contig.shape
        inv_temp = ctx.inv_temp

        if ctx.use_triton:
            grad_bias_contig = grad_log_bias.contiguous() if grad_log_bias is not None else torch.zeros_like(raw_contig)
            denom = float(B * T_q * (T_q - 1) // 2)
            if grad_mean_ret is not None and denom > 0.0:
                grad_ret_scaled = (grad_mean_ret.detach().float() / denom).contiguous()
            else:
                grad_ret_scaled = torch.zeros(H, device=raw_contig.device, dtype=torch.float32)

            grad_raw = torch.empty_like(raw_contig)
            row_grad_tau = torch.empty((B * H, T_q), device=raw_contig.device, dtype=torch.float32)
            grid = (T_q, B * H)
            _soft_mask_bwd_kernel[grid](
                raw_contig,
                tau_f,
                grad_bias_contig,
                grad_ret_scaled,
                grad_raw,
                row_grad_tau,
                inv_temp,
                H=H,
                T=T_q,
                BLOCK_K=ctx.block_k,
            )
            grad_tau = row_grad_tau.view(B, H, T_q).sum(dim=(0, 2))
            return grad_raw, grad_tau, None, None, None, None, None

        grad_raw, grad_tau = _pytorch_soft_mask_bwd(
            raw_contig, tau_f, grad_log_bias, grad_mean_ret, inv_temp, ctx.valid_non_self
        )
        return grad_raw, grad_tau, None, None, None, None, None


def fused_soft_mask_ops(
    raw_logits: torch.Tensor,
    tau_eff: torch.Tensor,
    inv_temp: float,
    causal_bool: torch.Tensor,
    is_self_token: torch.Tensor,
    *,
    is_standard_causal: bool = True,
    compute_hard_ret: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes `(log_bias, mean_ret, hard_ret)` using the fused Triton/analytical autograd op."""
    tau_1d = tau_eff.reshape(-1)
    return _FusedSoftMaskFn.apply(
        raw_logits,
        tau_1d,
        float(inv_temp),
        causal_bool,
        is_self_token,
        bool(is_standard_causal),
        bool(compute_hard_ret),
    )
