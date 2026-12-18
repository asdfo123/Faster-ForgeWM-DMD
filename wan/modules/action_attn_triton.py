"""Fused deterministic Triton tiny-sequence attention (fwd + bwd) for ActionModule.

Designed for ActionModule mouse attention where batch size B*S is large (e.g., 880)
and sequence lengths Lq, Lk are tiny (1..22) with head_dim D=64, H=16.
Each Triton program handles a single (b, h) slice completely in registers with no
K/V outer loop and zero atomicAdd in backward, giving fixed-order (atomic-free)
forward and backward kernels that are ~10x-45x faster than FA2/FA3 128x128 tile kernels on H20.
"""
import math
import os
import torch
import triton
import triton.language as tl


@triton.jit
def _tiny_seq_attn_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr, LSE_ptr,
    sq_b, sq_l, sq_h, sq_d,
    sk_b, sk_l, sk_h, sk_d,
    sv_b, sv_l, sv_h, sv_d,
    so_b, so_l, so_h, so_d,
    H, Lq, Lk,
    sm_scale,
    SAVE_LSE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    mask_m = offs_m < Lq
    mask_n = offs_n < Lk

    q_ptrs = Q_ptr + b * sq_b + h * sq_h + offs_m[:, None] * sq_l + offs_d[None, :] * sq_d
    k_ptrs = K_ptr + b * sk_b + h * sk_h + offs_n[:, None] * sk_l + offs_d[None, :] * sk_d
    v_ptrs = V_ptr + b * sv_b + h * sv_h + offs_n[:, None] * sv_l + offs_d[None, :] * sv_d

    q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
    k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
    v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

    scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * sm_scale
    scores = tl.where(mask_n[None, :], scores, -float("inf"))

    m_i = tl.max(scores, axis=1)
    p = tl.exp(scores - m_i[:, None])
    l_i = tl.sum(p, axis=1)
    lse = m_i + tl.log(l_i)
    p = p / l_i[:, None]

    o = tl.dot(p.to(q.dtype), v, out_dtype=tl.float32)

    o_ptrs = O_ptr + b * so_b + h * so_h + offs_m[:, None] * so_l + offs_d[None, :] * so_d
    tl.store(o_ptrs, o.to(q.dtype), mask=mask_m[:, None])

    if SAVE_LSE:
        lse_ptrs = LSE_ptr + pid * Lq + offs_m
        tl.store(lse_ptrs, lse, mask=mask_m)


@triton.jit
def _tiny_seq_attn_bwd_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr, DO_ptr, LSE_ptr,
    DQ_ptr, DK_ptr, DV_ptr,
    sq_b, sq_l, sq_h, sq_d,
    sk_b, sk_l, sk_h, sk_d,
    sv_b, sv_l, sv_h, sv_d,
    so_b, so_l, so_h, so_d,
    sdo_b, sdo_l, sdo_h, sdo_d,
    sdq_b, sdq_l, sdq_h, sdq_d,
    sdk_b, sdk_l, sdk_h, sdk_d,
    sdv_b, sdv_l, sdv_h, sdv_d,
    H, Lq, Lk,
    sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    mask_m = offs_m < Lq
    mask_n = offs_n < Lk

    q = tl.load(Q_ptr + b * sq_b + h * sq_h + offs_m[:, None] * sq_l + offs_d[None, :] * sq_d, mask=mask_m[:, None], other=0.0)
    k = tl.load(K_ptr + b * sk_b + h * sk_h + offs_n[:, None] * sk_l + offs_d[None, :] * sk_d, mask=mask_n[:, None], other=0.0)
    v = tl.load(V_ptr + b * sv_b + h * sv_h + offs_n[:, None] * sv_l + offs_d[None, :] * sv_d, mask=mask_n[:, None], other=0.0)
    o = tl.load(O_ptr + b * so_b + h * so_h + offs_m[:, None] * so_l + offs_d[None, :] * so_d, mask=mask_m[:, None], other=0.0)
    do = tl.load(DO_ptr + b * sdo_b + h * sdo_h + offs_m[:, None] * sdo_l + offs_d[None, :] * sdo_d, mask=mask_m[:, None], other=0.0)
    lse = tl.load(LSE_ptr + pid * Lq + offs_m, mask=mask_m, other=0.0)

    delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), axis=1)

    scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * sm_scale
    scores = tl.where(mask_n[None, :], scores, -float("inf"))
    p = tl.exp(scores - lse[:, None])
    p = tl.where(mask_m[:, None] & mask_n[None, :], p, 0.0)

    dv = tl.dot(tl.trans(p.to(do.dtype)), do, out_dtype=tl.float32)
    dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
    ds = p * (dp - delta[:, None]) * sm_scale
    ds_cast = ds.to(q.dtype)

    dq = tl.dot(ds_cast, k, out_dtype=tl.float32)
    dk = tl.dot(tl.trans(ds_cast), q, out_dtype=tl.float32)

    tl.store(DQ_ptr + b * sdq_b + h * sdq_h + offs_m[:, None] * sdq_l + offs_d[None, :] * sdq_d, dq.to(q.dtype), mask=mask_m[:, None])
    tl.store(DK_ptr + b * sdk_b + h * sdk_h + offs_n[:, None] * sdk_l + offs_d[None, :] * sdk_d, dk.to(k.dtype), mask=mask_n[:, None])
    tl.store(DV_ptr + b * sdv_b + h * sdv_h + offs_n[:, None] * sdv_l + offs_d[None, :] * sdv_d, dv.to(v.dtype), mask=mask_n[:, None])


def _choose_block_mn(Lq: int, Lk: int):
    if Lq <= 16 and Lk <= 16:
        return 16, 16, 2
    return 32, 32, 4


@torch.library.custom_op("forgewm::tiny_seq_attn_fwd", mutates_args=())
def tiny_seq_attn_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B, Lq, H, D = q.shape
    Lk = k.shape[1]
    assert D == 64 and Lq <= 32 and Lk <= 32
    o = torch.empty((B, Lq, H, D), device=q.device, dtype=q.dtype)
    lse = torch.empty((B, H, Lq), device=q.device, dtype=torch.float32)
    sm_scale = 1.0 / math.sqrt(D)
    bm, bn, nw = _choose_block_mn(Lq, Lk)
    grid = (B * H,)
    _tiny_seq_attn_fwd_kernel[grid](
        q, k, v, o, lse,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        H, Lq, Lk,
        sm_scale,
        SAVE_LSE=True,
        BLOCK_M=bm, BLOCK_N=bn, HEAD_DIM=64,
        num_warps=nw, num_stages=1,
    )
    return o, lse


@tiny_seq_attn_fwd.register_fake
def _tiny_seq_attn_fwd_fake(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    B, Lq, H, D = q.shape
    return (
        torch.empty((B, Lq, H, D), device=q.device, dtype=q.dtype),
        torch.empty((B, H, Lq), device=q.device, dtype=torch.float32),
    )


@torch.library.custom_op("forgewm::tiny_seq_attn_bwd", mutates_args=())
def tiny_seq_attn_bwd(
    do: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    o: torch.Tensor, lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, Lq, H, D = q.shape
    Lk = k.shape[1]
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    sm_scale = 1.0 / math.sqrt(D)
    bm, bn, nw = _choose_block_mn(Lq, Lk)
    grid = (B * H,)
    _tiny_seq_attn_bwd_kernel[grid](
        q, k, v, o, do, lse,
        dq, dk, dv,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        do.stride(0), do.stride(1), do.stride(2), do.stride(3),
        dq.stride(0), dq.stride(1), dq.stride(2), dq.stride(3),
        dk.stride(0), dk.stride(1), dk.stride(2), dk.stride(3),
        dv.stride(0), dv.stride(1), dv.stride(2), dv.stride(3),
        H, Lq, Lk,
        sm_scale,
        BLOCK_M=bm, BLOCK_N=bn, HEAD_DIM=64,
        num_warps=nw, num_stages=1,
    )
    return dq, dk, dv


@tiny_seq_attn_bwd.register_fake
def _tiny_seq_attn_bwd_fake(do, q, k, v, o, lse):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _setup_context(ctx, inputs, output):
    q, k, v = inputs
    o, lse = output
    ctx.save_for_backward(q, k, v, o, lse)


def _backward(ctx, do, _dlse):
    q, k, v, o, lse = ctx.saved_tensors
    return tiny_seq_attn_bwd(do, q, k, v, o, lse)


tiny_seq_attn_fwd.register_autograd(_backward, setup_context=_setup_context)


class _TinySeqAttnTFirstFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        B, Lq, H, D = q.shape
        Lk = k.shape[1]
        assert D == 64 and Lq <= 32 and Lk <= 32
        o = torch.empty((Lq, B, H, D), device=q.device, dtype=q.dtype)
        o_view = o.transpose(0, 1)  # [B, Lq, H, D]
        lse = torch.empty((B, H, Lq), device=q.device, dtype=torch.float32)
        sm_scale = 1.0 / math.sqrt(D)
        bm, bn, nw = _choose_block_mn(Lq, Lk)
        _tiny_seq_attn_fwd_kernel[(B * H,)](
            q, k, v, o_view, lse,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            o_view.stride(0), o_view.stride(1), o_view.stride(2), o_view.stride(3),
            H, Lq, Lk,
            sm_scale,
            SAVE_LSE=True,
            BLOCK_M=bm, BLOCK_N=bn, HEAD_DIM=64,
            num_warps=nw, num_stages=1,
        )
        ctx.save_for_backward(q, k, v, o_view, lse)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o_view, lse = ctx.saved_tensors
        do_view = do.transpose(0, 1)  # [B, Lq, H, D]
        B, Lq, H, D = q.shape
        Lk = k.shape[1]
        dq = torch.empty((B, Lq, H, D), device=q.device, dtype=q.dtype)
        dk = torch.empty((B, Lk, H, D), device=k.device, dtype=k.dtype)
        dv = torch.empty((B, Lk, H, D), device=v.device, dtype=v.dtype)
        sm_scale = 1.0 / math.sqrt(D)
        bm, bn, nw = _choose_block_mn(Lq, Lk)
        _tiny_seq_attn_bwd_kernel[(B * H,)](
            q, k, v, o_view, do_view, lse,
            dq, dk, dv,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            o_view.stride(0), o_view.stride(1), o_view.stride(2), o_view.stride(3),
            do_view.stride(0), do_view.stride(1), do_view.stride(2), do_view.stride(3),
            dq.stride(0), dq.stride(1), dq.stride(2), dq.stride(3),
            dk.stride(0), dk.stride(1), dk.stride(2), dk.stride(3),
            dv.stride(0), dv.stride(1), dv.stride(2), dv.stride(3),
            H, Lq, Lk,
            sm_scale,
            BLOCK_M=bm, BLOCK_N=bn, HEAD_DIM=64,
            num_warps=nw, num_stages=1,
        )
        return dq, dk, dv


def tiny_seq_attn(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out_t_first: bool = False
) -> torch.Tensor:
    """Stride-aware fused deterministic Triton attention for D=64, Lq<=32, Lk<=32."""
    if out_t_first or (
        os.environ.get("FORGEWM_DMD_OPT_FUSED_OPS", "0") == "1"
        and not (torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad))
    ):
        if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
            return _TinySeqAttnTFirstFn.apply(q, k, v)
        B, Lq, H, D = q.shape
        Lk = k.shape[1]
        assert D == 64 and Lq <= 32 and Lk <= 32
        if out_t_first:
            o = torch.empty((Lq, B, H, D), device=q.device, dtype=q.dtype)
            o_view = o.transpose(0, 1)
        else:
            o = torch.empty((B, Lq, H, D), device=q.device, dtype=q.dtype)
            o_view = o
        sm_scale = 1.0 / math.sqrt(D)
        bm, bn, nw = _choose_block_mn(Lq, Lk)
        _tiny_seq_attn_fwd_kernel[(B * H,)](
            q, k, v, o_view, o_view,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            o_view.stride(0), o_view.stride(1), o_view.stride(2), o_view.stride(3),
            H, Lq, Lk,
            sm_scale,
            SAVE_LSE=False,
            BLOCK_M=bm, BLOCK_N=bn, HEAD_DIM=64,
            num_warps=nw, num_stages=1,
        )
        return o
    o, _ = tiny_seq_attn_fwd(q, k, v)
    return o
