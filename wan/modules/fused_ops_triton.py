"""Deterministic fused Triton kernels (fwd + bwd) for Wan / CausalWan / ActionModule.

All kernels use:
- Direct zero-overhead Triton dispatch under `no_grad` (avoiding autograd wrapper overhead
  on the ~90% no_grad rollout/teacher calls).
- Clean `torch.autograd.Function` with deterministic two-stage reductions (zero atomicAdd)
  when `torch.is_grad_enabled()`.

Fused operators:
1. fused_qk_norm_rope_3d:    Fuses WanRMSNorm(q) + 3D-RoPE(q) AND WanRMSNorm(k) + 3D-RoPE(k)
                             into ONE Triton kernel launch & ONE HBM pass (with cached 3D cos/sin).
2. fused_action_norm_rope_1d: Fuses ActionModule weightless RMSNorm + 1D RoPE in ONE pass
                             (stride-aware for both mouse [M, T, H, 64] and keyboard [T, S, H, 64]).
3. fused_wan_rms_norm:       Fused WanRMSNorm (for cross-attention norm_q / norm_k).
4. fused_adaln_layernorm:    Fused LayerNorm(x, no affine) * (1 + scale) + shift.
5. fused_gated_residual:     Fused x + y * gate.
"""
import os
import torch
import triton
import triton.language as tl


def _as_2d_rows(t: torch.Tensor, G: int, C: int) -> torch.Tensor:
    """Zero-copy [G, C] view for strided AdaLN/gate chunk views when inner dim is contiguous."""
    if os.environ.get("FORGEWM_DMD_OPT_ZERO_COPY", "0") == "1":
        if t.ndim == 4 and t.shape[0] == 1 and t.shape[2] == 1:
            t2 = t.squeeze(0).squeeze(1)
            if t2.stride(1) == 1:
                return t2
        elif t.ndim == 3 and t.shape[0] == 1:
            t2 = t.squeeze(0)
            if t2.stride(1) == 1:
                return t2
        elif t.ndim == 3 and t.shape[1] == 1:
            t2 = t.squeeze(1)
            if t2.stride(1) == 1:
                return t2
        t2 = t.reshape(G, C)
        return t2 if t2.stride(1) == 1 else t2.contiguous()
    return t.reshape(G, C).contiguous()

# ---------------------------------------------------------------------------
# 1. Fused QK-RMSNorm + 3D-RoPE (1 kernel for both Q and K, cached 3D cos/sin)
# ---------------------------------------------------------------------------

_ROPE_3D_CACHE: dict = {}


def get_cached_wan_rope_3d_cos_sin(
    freqs: torch.Tensor, f: int, h: int, w: int, start_frame: int, head_half: int
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (freqs.data_ptr(), str(freqs.device), f, h, w, start_frame, head_half)
    cached = _ROPE_3D_CACHE.get(key)
    if cached is not None:
        return cached
    c = head_half
    parts = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    freqs_3d = torch.cat(
        [
            parts[0][start_frame:start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
            parts[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            parts[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    ).reshape(f * h * w, c)
    cos = freqs_3d.real.contiguous().to(torch.float32)
    sin = freqs_3d.imag.contiguous().to(torch.float32)
    if len(_ROPE_3D_CACHE) > 64:
        _ROPE_3D_CACHE.clear()
    _ROPE_3D_CACHE[key] = (cos, sin)
    return cos, sin


@triton.jit
def _qk_norm_rope_3d_fwd_kernel(
    Q_ptr, K_ptr, WQ_ptr, WK_ptr, COS_ptr, SIN_ptr,
    QO_ptr, KO_ptr, RSTD_Q_ptr, RSTD_K_ptr,
    sq_row, sk_row, sqo_row, sko_row, sc_s,
    B, S,
    eps,
    SAVE_RSTD: tl.constexpr,
    NUM_HEADS: tl.constexpr,   # 12
    HEAD_DIM: tl.constexpr,    # 128
    HALF_D: tl.constexpr,      # 64
    C_DIM: tl.constexpr,       # 1536
    BLOCK_C: tl.constexpr,     # 2048
):
    # Grid = (2 * B * S,): first B*S rows process Q, next B*S rows process K!
    pid = tl.program_id(0)
    total_rows = B * S
    is_k = pid >= total_rows
    row = tl.where(is_k, pid - total_rows, pid)
    s_idx = row % S

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C_DIM

    x_ptr = tl.where(is_k, K_ptr + row * sk_row, Q_ptr + row * sq_row)
    w_ptr = tl.where(is_k, WK_ptr, WQ_ptr)
    o_ptr = tl.where(is_k, KO_ptr + row * sko_row, QO_ptr + row * sqo_row)

    x = tl.load(x_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / C_DIM
    rstd = tl.rsqrt(var + eps)
    if SAVE_RSTD:
        rstd_ptr = tl.where(is_k, RSTD_K_ptr + row, RSTD_Q_ptr + row)
        tl.store(rstd_ptr, rstd)

    # Match WanRMSNorm rounding: (x * rstd).to(bf16) * weight
    w = tl.load(w_ptr + offs_c, mask=mask_c, other=1.0).to(tl.float32)
    x_norm = (x * rstd).to(QO_ptr.dtype.element_ty).to(tl.float32) * w

    # Apply 3D RoPE across all heads in registers!
    # offs_c = head * HEAD_DIM + d_in_head -> pair_idx = (offs_c % HEAD_DIM) // 2
    pair_idx = (offs_c % HEAD_DIM) // 2
    cos = tl.load(COS_ptr + s_idx * sc_s + pair_idx, mask=mask_c, other=1.0)
    sin = tl.load(SIN_ptr + s_idx * sc_s + pair_idx, mask=mask_c, other=0.0)

    # Split [BLOCK_C] into even/odd pairs via reshape (BLOCK_C // 2, 2) -> tl.split
    x_re, x_im = tl.split(tl.reshape(x_norm, (BLOCK_C // 2, 2)))
    c_re, _ = tl.split(tl.reshape(cos, (BLOCK_C // 2, 2)))
    s_re, _ = tl.split(tl.reshape(sin, (BLOCK_C // 2, 2)))

    y_re = x_re * c_re - x_im * s_re
    y_im = x_re * s_re + x_im * c_re
    y = tl.reshape(tl.join(y_re, y_im), (BLOCK_C,)).to(QO_ptr.dtype.element_ty)

    tl.store(o_ptr + offs_c, y, mask=mask_c)


@triton.jit
def _qk_norm_rope_3d_bwd_kernel(
    DQO_ptr, DKO_ptr, Q_ptr, K_ptr, WQ_ptr, WK_ptr,
    COS_ptr, SIN_ptr, RSTD_Q_ptr, RSTD_K_ptr,
    DQ_ptr, DK_ptr, DWQ_PART_ptr, DWK_PART_ptr,
    sdqo_row, sdko_row, sq_row, sk_row, sdq_row, sdk_row, sc_s,
    N_ROWS, S,
    ROWS_PER_PROG: tl.constexpr,
    PROGS_PER_HALF: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    C_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Grid = (2 * PROGS_PER_HALF,): first half processes Q, second half processes K.
    pid = tl.program_id(0)
    is_k = pid >= PROGS_PER_HALF
    local_pid = tl.where(is_k, pid - PROGS_PER_HALF, pid)
    row_start = local_pid * ROWS_PER_PROG
    row_end = tl.minimum(row_start + ROWS_PER_PROG, N_ROWS)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C_DIM
    pair_idx = (offs_c % HEAD_DIM) // 2

    w_ptr = tl.where(is_k, WK_ptr, WQ_ptr)
    w = tl.load(w_ptr + offs_c, mask=mask_c, other=1.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    inv_c = 1.0 / C_DIM

    for row in range(row_start, row_end):
        s_idx = row % S
        do_ptr = tl.where(is_k, DKO_ptr + row * sdko_row, DQO_ptr + row * sdqo_row)
        x_ptr = tl.where(is_k, K_ptr + row * sk_row, Q_ptr + row * sq_row)
        dx_ptr = tl.where(is_k, DK_ptr + row * sdk_row, DQ_ptr + row * sdq_row)
        rstd_ptr = tl.where(is_k, RSTD_K_ptr + row, RSTD_Q_ptr + row)

        do = tl.load(do_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        cos = tl.load(COS_ptr + s_idx * sc_s + pair_idx, mask=mask_c, other=1.0)
        sin = tl.load(SIN_ptr + s_idx * sc_s + pair_idx, mask=mask_c, other=0.0)

        # Inverse 3D RoPE on grad_out
        do_re, do_im = tl.split(tl.reshape(do, (BLOCK_C // 2, 2)))
        c_re, _ = tl.split(tl.reshape(cos, (BLOCK_C // 2, 2)))
        s_re, _ = tl.split(tl.reshape(sin, (BLOCK_C // 2, 2)))
        dy_re = do_re * c_re + do_im * s_re
        dy_im = do_im * c_re - do_re * s_re
        dy = tl.reshape(tl.join(dy_re, dy_im), (BLOCK_C,))

        # RMSNorm backward
        x = tl.load(x_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr)
        x_hat = x * rstd
        dw_acc += dy * x_hat.to(Q_ptr.dtype.element_ty).to(tl.float32)
        dy_w = tl.where(mask_c, dy * w, 0.0)
        dot = tl.sum(dy_w * x_hat, axis=0) * inv_c
        dx = rstd * (dy_w - x_hat * dot)
        tl.store(dx_ptr + offs_c, dx.to(DQ_ptr.dtype.element_ty), mask=mask_c)

    part_ptr = tl.where(is_k, DWK_PART_ptr + local_pid * C_DIM, DWQ_PART_ptr + local_pid * C_DIM)
    tl.store(part_ptr + offs_c, dw_acc, mask=mask_c)


class _FusedQKNormRope3DFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_raw, k_raw, w_q, w_k, cos, sin, eps, num_heads, head_dim):
        # q_raw, k_raw: [B, S, C] where C = num_heads * head_dim
        B, S, C = q_raw.shape
        N = B * S
        q2 = q_raw.reshape(N, C)
        k2 = k_raw.reshape(N, C)
        if q2.stride(1) != 1:
            q2 = q2.contiguous()
        if k2.stride(1) != 1:
            k2 = k2.contiguous()
        qo = torch.empty((N, C), device=q_raw.device, dtype=q_raw.dtype)
        ko = torch.empty((N, C), device=k_raw.device, dtype=k_raw.dtype)
        rstd_q = torch.empty((N,), device=q_raw.device, dtype=torch.float32)
        rstd_k = torch.empty((N,), device=k_raw.device, dtype=torch.float32)
        block_c = triton.next_power_of_2(C)
        _qk_norm_rope_3d_fwd_kernel[(2 * N,)](
            q2, k2, w_q, w_k, cos, sin,
            qo, ko, rstd_q, rstd_k,
            q2.stride(0), k2.stride(0), qo.stride(0), ko.stride(0), cos.stride(0),
            B, S, eps,
            SAVE_RSTD=True, NUM_HEADS=num_heads, HEAD_DIM=head_dim,
            HALF_D=head_dim // 2, C_DIM=C, BLOCK_C=block_c,
            num_warps=8,
        )
        ctx.save_for_backward(q2, k2, w_q, w_k, cos, sin, rstd_q, rstd_k)
        ctx.meta = (B, S, C, head_dim)
        return qo.view(B, S, num_heads, head_dim), ko.view(B, S, num_heads, head_dim)

    @staticmethod
    def backward(ctx, dqo, dko):
        q2, k2, w_q, w_k, cos, sin, rstd_q, rstd_k = ctx.saved_tensors
        B, S, C, head_dim = ctx.meta
        N = B * S
        dqo2 = dqo.reshape(N, C)
        dko2 = dko.reshape(N, C)
        if dqo2.stride(1) != 1:
            dqo2 = dqo2.contiguous()
        if dko2.stride(1) != 1:
            dko2 = dko2.contiguous()
        dq = torch.empty((N, C), device=q2.device, dtype=q2.dtype)
        dk = torch.empty((N, C), device=k2.device, dtype=k2.dtype)
        block_c = triton.next_power_of_2(C)
        rows_per_prog = max(1, min(64, triton.cdiv(N, 78)))
        progs_per_half = triton.cdiv(N, rows_per_prog)
        dwq_part = torch.empty((progs_per_half, C), device=q2.device, dtype=torch.float32)
        dwk_part = torch.empty((progs_per_half, C), device=k2.device, dtype=torch.float32)
        _qk_norm_rope_3d_bwd_kernel[(2 * progs_per_half,)](
            dqo2, dko2, q2, k2, w_q, w_k, cos, sin, rstd_q, rstd_k,
            dq, dk, dwq_part, dwk_part,
            dqo2.stride(0), dko2.stride(0), q2.stride(0), k2.stride(0),
            dq.stride(0), dk.stride(0), cos.stride(0),
            N, S,
            ROWS_PER_PROG=rows_per_prog, PROGS_PER_HALF=progs_per_half,
            HEAD_DIM=head_dim, C_DIM=C, BLOCK_C=block_c,
            num_warps=8,
        )
        dwq = dwq_part.sum(dim=0).to(w_q.dtype)
        dwk = dwk_part.sum(dim=0).to(w_k.dtype)
        return dq.view(B, S, C), dk.view(B, S, C), dwq, dwk, None, None, None, None, None


def fused_qk_norm_rope_3d(
    q_raw: torch.Tensor, k_raw: torch.Tensor,
    w_q: torch.Tensor, w_k: torch.Tensor,
    grid_sizes, freqs: torch.Tensor, eps: float,
    num_heads: int, head_dim: int, start_frame: int = 0,
    ko_out: torch.Tensor = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q/K RMSNorm + 3D RoPE. Returns (q_roped, k_roped) of shape [B, S, num_heads, head_dim]."""
    f, h, w = grid_sizes.tolist() if isinstance(grid_sizes, torch.Tensor) else grid_sizes
    cos, sin = get_cached_wan_rope_3d_cos_sin(freqs, f, h, w, start_frame, head_dim // 2)
    if torch.is_grad_enabled() and (q_raw.requires_grad or k_raw.requires_grad or w_q.requires_grad or w_k.requires_grad):
        return _FusedQKNormRope3DFn.apply(q_raw, k_raw, w_q, w_k, cos, sin, eps, num_heads, head_dim)
    # Zero-overhead no_grad direct launch
    B, S, C = q_raw.shape
    N = B * S
    q2 = q_raw.reshape(N, C)
    k2 = k_raw.reshape(N, C)
    if q2.stride(1) != 1:
        q2 = q2.contiguous()
    if k2.stride(1) != 1:
        k2 = k2.contiguous()
    qo = torch.empty((N, C), device=q_raw.device, dtype=q_raw.dtype)
    if ko_out is not None and ko_out.is_contiguous() and ko_out.dtype == k_raw.dtype:
        ko = ko_out.view(N, C)
    else:
        ko = torch.empty((N, C), device=k_raw.device, dtype=k_raw.dtype)
    block_c = triton.next_power_of_2(C)
    _qk_norm_rope_3d_fwd_kernel[(2 * N,)](
        q2, k2, w_q, w_k, cos, sin,
        qo, ko, qo, ko,
        q2.stride(0), k2.stride(0), qo.stride(0), ko.stride(0), cos.stride(0),
        B, S, eps,
        SAVE_RSTD=False, NUM_HEADS=num_heads, HEAD_DIM=head_dim,
        HALF_D=head_dim // 2, C_DIM=C, BLOCK_C=block_c,
        num_warps=8,
    )
    return qo.view(B, S, num_heads, head_dim), ko.view(B, S, num_heads, head_dim)


# ---------------------------------------------------------------------------
# 2. Fused ActionModule RMSNorm (weightless) + 1D RoPE (stride-aware!)
# ---------------------------------------------------------------------------

_ACTION_ROPE_1D_CACHE: dict = {}


def get_cached_action_rope_1d_cos_sin(
    freqs_cos: torch.Tensor, freqs_sin: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache ActionModule's CPU 1D RoPE tables on GPU (zero per-call H2D copies)."""
    key = (freqs_cos.data_ptr(), freqs_sin.data_ptr(), str(device))
    cached = _ACTION_ROPE_1D_CACHE.get(key)
    if cached is not None:
        return cached
    cos = freqs_cos.to(device=device, dtype=torch.float32).contiguous()
    sin = freqs_sin.to(device=device, dtype=torch.float32).contiguous()
    if len(_ACTION_ROPE_1D_CACHE) > 32:
        _ACTION_ROPE_1D_CACHE.clear()
    _ACTION_ROPE_1D_CACHE[key] = (cos, sin)
    return cos, sin


@triton.jit
def _action_qk_norm_rope_1d_fwd_kernel(
    Q_ptr, K_ptr, COS_ptr, SIN_ptr,
    QO_ptr, KO_ptr, RSTD_Q_ptr, RSTD_K_ptr,
    sq_m, sq_t, sq_h, sq_d,
    sk_m, sk_t, sk_h, sk_d,
    sqo_m, sqo_t, sqo_h, sqo_d,
    sko_m, sko_t, sko_h, sko_d,
    sc_t, sc_d,
    M, T, H,
    eps,
    SAVE_RSTD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    # Grid = (cdiv(M, BLOCK_M), 2 * T * H): first T*H for Q, second T*H for K.
    pid_m = tl.program_id(0)
    pid_th = tl.program_id(1)
    th_total = T * H
    is_k = pid_th >= th_total
    local_th = tl.where(is_k, pid_th - th_total, pid_th)
    t = local_th // H
    h = local_th % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_c = tl.arange(0, HALF_D)
    mask_m = offs_m < M

    cos = tl.load(COS_ptr + t * sc_t + (2 * offs_c) * sc_d).to(tl.float32)
    sin = tl.load(SIN_ptr + t * sc_t + (2 * offs_c) * sc_d).to(tl.float32)

    if is_k:
        x_ptrs = K_ptr + t * sk_t + h * sk_h + offs_m[:, None] * sk_m + offs_d[None, :] * sk_d
        o_ptrs = KO_ptr + t * sko_t + h * sko_h + offs_m[:, None] * sko_m + offs_d[None, :] * sko_d
    else:
        x_ptrs = Q_ptr + t * sq_t + h * sq_h + offs_m[:, None] * sq_m + offs_d[None, :] * sq_d
        o_ptrs = QO_ptr + t * sqo_t + h * sqo_h + offs_m[:, None] * sqo_m + offs_d[None, :] * sqo_d

    x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=1) / HEAD_DIM
    rstd = tl.rsqrt(var + eps)
    if SAVE_RSTD:
        rstd_base = tl.where(is_k, RSTD_K_ptr, RSTD_Q_ptr)
        tl.store(rstd_base + local_th * M + offs_m, rstd, mask=mask_m)
    x_norm = (x * rstd[:, None]).to(QO_ptr.dtype.element_ty).to(tl.float32)

    x0, x1 = tl.split(tl.reshape(x_norm, (BLOCK_M, HALF_D, 2)))
    y0 = x0 * cos[None, :] - x1 * sin[None, :]
    y1 = x1 * cos[None, :] + x0 * sin[None, :]
    y = tl.reshape(tl.join(y0, y1), (BLOCK_M, HEAD_DIM)).to(QO_ptr.dtype.element_ty)

    tl.store(o_ptrs, y, mask=mask_m[:, None])


@triton.jit
def _action_qk_norm_rope_1d_bwd_kernel(
    DQO_ptr, DKO_ptr, Q_ptr, K_ptr, COS_ptr, SIN_ptr,
    RSTD_Q_ptr, RSTD_K_ptr, DQ_ptr, DK_ptr,
    sdqo_m, sdqo_t, sdqo_h, sdqo_d,
    sdko_m, sdko_t, sdko_h, sdko_d,
    sq_m, sq_t, sq_h, sq_d,
    sk_m, sk_t, sk_h, sk_d,
    sdq_m, sdq_t, sdq_h, sdq_d,
    sdk_m, sdk_t, sdk_h, sdk_d,
    sc_t, sc_d,
    M, T, H,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_th = tl.program_id(1)
    th_total = T * H
    is_k = pid_th >= th_total
    local_th = tl.where(is_k, pid_th - th_total, pid_th)
    t = local_th // H
    h = local_th % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_c = tl.arange(0, HALF_D)
    mask_m = offs_m < M

    cos = tl.load(COS_ptr + t * sc_t + (2 * offs_c) * sc_d).to(tl.float32)
    sin = tl.load(SIN_ptr + t * sc_t + (2 * offs_c) * sc_d).to(tl.float32)

    if is_k:
        do_ptrs = DKO_ptr + t * sdko_t + h * sdko_h + offs_m[:, None] * sdko_m + offs_d[None, :] * sdko_d
        x_ptrs = K_ptr + t * sk_t + h * sk_h + offs_m[:, None] * sk_m + offs_d[None, :] * sk_d
        dx_ptrs = DK_ptr + t * sdk_t + h * sdk_h + offs_m[:, None] * sdk_m + offs_d[None, :] * sdk_d
        rstd = tl.load(RSTD_K_ptr + local_th * M + offs_m, mask=mask_m, other=0.0)
    else:
        do_ptrs = DQO_ptr + t * sdqo_t + h * sdqo_h + offs_m[:, None] * sdqo_m + offs_d[None, :] * sdqo_d
        x_ptrs = Q_ptr + t * sq_t + h * sq_h + offs_m[:, None] * sq_m + offs_d[None, :] * sq_d
        dx_ptrs = DQ_ptr + t * sdq_t + h * sdq_h + offs_m[:, None] * sdq_m + offs_d[None, :] * sdq_d
        rstd = tl.load(RSTD_Q_ptr + local_th * M + offs_m, mask=mask_m, other=0.0)

    do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
    do0, do1 = tl.split(tl.reshape(do, (BLOCK_M, HALF_D, 2)))
    dy0 = do0 * cos[None, :] + do1 * sin[None, :]
    dy1 = do1 * cos[None, :] - do0 * sin[None, :]
    dy = tl.reshape(tl.join(dy0, dy1), (BLOCK_M, HEAD_DIM))

    x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
    x_hat = x * rstd[:, None]
    dot = tl.sum(dy * x_hat, axis=1) / HEAD_DIM
    dx = rstd[:, None] * (dy - x_hat * dot[:, None])
    tl.store(dx_ptrs, dx.to(DQ_ptr.dtype.element_ty), mask=mask_m[:, None])


def _layout_dims_strides(t: torch.Tensor, t_first: bool):
    if t_first:
        T, M, H, D = t.shape
        return M, T, H, D, t.stride(1), t.stride(0), t.stride(2), t.stride(3)
    M, T, H, D = t.shape
    return M, T, H, D, t.stride(0), t.stride(1), t.stride(2), t.stride(3)


class _FusedActionQKNormRope1DFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin, eps, in_t_first, out_t_first):
        M, T, H, D, sq_m, sq_t, sq_h, sq_d = _layout_dims_strides(q, in_t_first)
        _, _, _, _, sk_m, sk_t, sk_h, sk_d = _layout_dims_strides(k, in_t_first)
        out_shape = (T, M, H, D) if out_t_first else (M, T, H, D)
        qo = torch.empty(out_shape, device=q.device, dtype=q.dtype)
        ko = torch.empty(out_shape, device=k.device, dtype=k.dtype)
        _, _, _, _, sqo_m, sqo_t, sqo_h, sqo_d = _layout_dims_strides(qo, out_t_first)
        _, _, _, _, sko_m, sko_t, sko_h, sko_d = _layout_dims_strides(ko, out_t_first)
        rstd_q = torch.empty((T * H, M), device=q.device, dtype=torch.float32)
        rstd_k = torch.empty((T * H, M), device=k.device, dtype=torch.float32)
        block_m = 32 if M >= 32 else max(1, triton.next_power_of_2(M))
        grid = (triton.cdiv(M, block_m), 2 * T * H)
        _action_qk_norm_rope_1d_fwd_kernel[grid](
            q, k, cos, sin, qo, ko, rstd_q, rstd_k,
            sq_m, sq_t, sq_h, sq_d,
            sk_m, sk_t, sk_h, sk_d,
            sqo_m, sqo_t, sqo_h, sqo_d,
            sko_m, sko_t, sko_h, sko_d,
            cos.stride(0), cos.stride(1),
            M, T, H, eps,
            SAVE_RSTD=True, HEAD_DIM=D, HALF_D=D // 2, BLOCK_M=block_m,
            num_warps=4 if block_m >= 16 else 2,
        )
        ctx.save_for_backward(q, k, cos, sin, rstd_q, rstd_k)
        ctx.meta = (in_t_first, out_t_first)
        return qo, ko

    @staticmethod
    def backward(ctx, dqo, dko):
        q, k, cos, sin, rstd_q, rstd_k = ctx.saved_tensors
        in_t_first, out_t_first = ctx.meta
        M, T, H, D, sq_m, sq_t, sq_h, sq_d = _layout_dims_strides(q, in_t_first)
        _, _, _, _, sk_m, sk_t, sk_h, sk_d = _layout_dims_strides(k, in_t_first)
        _, _, _, _, sdqo_m, sdqo_t, sdqo_h, sdqo_d = _layout_dims_strides(dqo, out_t_first)
        _, _, _, _, sdko_m, sdko_t, sdko_h, sdko_d = _layout_dims_strides(dko, out_t_first)
        dq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        dk = torch.empty(k.shape, device=k.device, dtype=k.dtype)
        _, _, _, _, sdq_m, sdq_t, sdq_h, sdq_d = _layout_dims_strides(dq, in_t_first)
        _, _, _, _, sdk_m, sdk_t, sdk_h, sdk_d = _layout_dims_strides(dk, in_t_first)
        block_m = 32 if M >= 32 else max(1, triton.next_power_of_2(M))
        grid = (triton.cdiv(M, block_m), 2 * T * H)
        _action_qk_norm_rope_1d_bwd_kernel[grid](
            dqo, dko, q, k, cos, sin, rstd_q, rstd_k, dq, dk,
            sdqo_m, sdqo_t, sdqo_h, sdqo_d,
            sdko_m, sdko_t, sdko_h, sdko_d,
            sq_m, sq_t, sq_h, sq_d,
            sk_m, sk_t, sk_h, sk_d,
            sdq_m, sdq_t, sdq_h, sdq_d,
            sdk_m, sdk_t, sdk_h, sdk_d,
            cos.stride(0), cos.stride(1),
            M, T, H,
            HEAD_DIM=D, HALF_D=D // 2, BLOCK_M=block_m,
            num_warps=4 if block_m >= 16 else 2,
        )
        return dq, dk, None, None, None, None, None


def fused_action_qk_norm_rope_1d(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    eps: float = 1e-6, in_t_first: bool = True, out_t_first: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q+K weightless RMSNorm + 1D RoPE (1 kernel, optional layout transpose)."""
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad):
        return _FusedActionQKNormRope1DFn.apply(q, k, cos, sin, eps, in_t_first, out_t_first)
    M, T, H, D, sq_m, sq_t, sq_h, sq_d = _layout_dims_strides(q, in_t_first)
    _, _, _, _, sk_m, sk_t, sk_h, sk_d = _layout_dims_strides(k, in_t_first)
    out_shape = (T, M, H, D) if out_t_first else (M, T, H, D)
    qo = torch.empty(out_shape, device=q.device, dtype=q.dtype)
    ko = torch.empty(out_shape, device=k.device, dtype=k.dtype)
    _, _, _, _, sqo_m, sqo_t, sqo_h, sqo_d = _layout_dims_strides(qo, out_t_first)
    _, _, _, _, sko_m, sko_t, sko_h, sko_d = _layout_dims_strides(ko, out_t_first)
    block_m = 32 if M >= 32 else max(1, triton.next_power_of_2(M))
    grid = (triton.cdiv(M, block_m), 2 * T * H)
    _action_qk_norm_rope_1d_fwd_kernel[grid](
        q, k, cos, sin, qo, ko, qo, ko,
        sq_m, sq_t, sq_h, sq_d,
        sk_m, sk_t, sk_h, sk_d,
        sqo_m, sqo_t, sqo_h, sqo_d,
        sko_m, sko_t, sko_h, sko_d,
        cos.stride(0), cos.stride(1),
        M, T, H, eps,
        SAVE_RSTD=False, HEAD_DIM=D, HALF_D=D // 2, BLOCK_M=block_m,
        num_warps=4 if block_m >= 16 else 2,
    )
    return qo, ko


@triton.jit
def _action_norm_rope_1d_fwd_kernel(
    X_ptr, COS_ptr, SIN_ptr, OUT_ptr, RSTD_ptr,
    sx_m, sx_t, sx_h, sx_d,
    so_m, so_t, so_h, so_d,
    sc_t, sc_d,
    M, T, H,
    eps,
    SAVE_RSTD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_th = tl.program_id(1)
    t = pid_th // H
    h = pid_th % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_c = tl.arange(0, HALF_D)
    mask_m = offs_m < M

    cos = tl.load(COS_ptr + t * sc_t + (2 * offs_c) * sc_d).to(tl.float32)
    sin = tl.load(SIN_ptr + t * sc_t + (2 * offs_c) * sc_d).to(tl.float32)

    x_ptrs = X_ptr + t * sx_t + h * sx_h + offs_m[:, None] * sx_m + offs_d[None, :] * sx_d
    x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)

    # Weightless RMSNorm along HEAD_DIM
    var = tl.sum(x * x, axis=1) / HEAD_DIM
    rstd = tl.rsqrt(var + eps)
    if SAVE_RSTD:
        rstd_ptrs = RSTD_ptr + (pid_th * M) + offs_m
        tl.store(rstd_ptrs, rstd, mask=mask_m)
    x_norm = (x * rstd[:, None]).to(OUT_ptr.dtype.element_ty).to(tl.float32)

    # 1D RoPE in registers
    x0, x1 = tl.split(tl.reshape(x_norm, (BLOCK_M, HALF_D, 2)))
    y0 = x0 * cos[None, :] - x1 * sin[None, :]
    y1 = x1 * cos[None, :] + x0 * sin[None, :]
    y = tl.reshape(tl.join(y0, y1), (BLOCK_M, HEAD_DIM)).to(OUT_ptr.dtype.element_ty)

    o_ptrs = OUT_ptr + t * so_t + h * so_h + offs_m[:, None] * so_m + offs_d[None, :] * so_d
    tl.store(o_ptrs, y, mask=mask_m[:, None])


@triton.jit
def _action_norm_rope_1d_bwd_kernel(
    DO_ptr, X_ptr, COS_ptr, SIN_ptr, RSTD_ptr, DX_ptr,
    sdo_m, sdo_t, sdo_h, sdo_d,
    sx_m, sx_t, sx_h, sx_d,
    sdx_m, sdx_t, sdx_h, sdx_d,
    sc_t, sc_d,
    M, T, H,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_th = tl.program_id(1)
    t = pid_th // H
    h = pid_th % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_c = tl.arange(0, HALF_D)
    mask_m = offs_m < M

    cos = tl.load(COS_ptr + t * sc_t + (2 * offs_c) * sc_d).to(tl.float32)
    sin = tl.load(SIN_ptr + t * sc_t + (2 * offs_c) * sc_d).to(tl.float32)

    do = tl.load(DO_ptr + t * sdo_t + h * sdo_h + offs_m[:, None] * sdo_m + offs_d[None, :] * sdo_d, mask=mask_m[:, None], other=0.0).to(tl.float32)
    do0, do1 = tl.split(tl.reshape(do, (BLOCK_M, HALF_D, 2)))
    dy0 = do0 * cos[None, :] + do1 * sin[None, :]
    dy1 = do1 * cos[None, :] - do0 * sin[None, :]
    dy = tl.reshape(tl.join(dy0, dy1), (BLOCK_M, HEAD_DIM))

    x = tl.load(X_ptr + t * sx_t + h * sx_h + offs_m[:, None] * sx_m + offs_d[None, :] * sx_d, mask=mask_m[:, None], other=0.0).to(tl.float32)
    rstd = tl.load(RSTD_ptr + (pid_th * M) + offs_m, mask=mask_m, other=0.0)
    x_hat = x * rstd[:, None]
    dot = tl.sum(dy * x_hat, axis=1) / HEAD_DIM
    dx = rstd[:, None] * (dy - x_hat * dot[:, None])

    dx_ptrs = DX_ptr + t * sdx_t + h * sdx_h + offs_m[:, None] * sdx_m + offs_d[None, :] * sdx_d
    tl.store(dx_ptrs, dx.to(DX_ptr.dtype.element_ty), mask=mask_m[:, None])


class _FusedActionNormRope1DFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, eps, t_first):
        if t_first:
            T, M, H, D = x.shape
            out = torch.empty((T, M, H, D), device=x.device, dtype=x.dtype)
            sx_m, sx_t, sx_h, sx_d = x.stride(1), x.stride(0), x.stride(2), x.stride(3)
            so_m, so_t, so_h, so_d = out.stride(1), out.stride(0), out.stride(2), out.stride(3)
        else:
            M, T, H, D = x.shape
            out = torch.empty((M, T, H, D), device=x.device, dtype=x.dtype)
            sx_m, sx_t, sx_h, sx_d = x.stride(0), x.stride(1), x.stride(2), x.stride(3)
            so_m, so_t, so_h, so_d = out.stride(0), out.stride(1), out.stride(2), out.stride(3)
        rstd = torch.empty((T * H, M), device=x.device, dtype=torch.float32)
        block_m = 32 if M >= 32 else max(1, triton.next_power_of_2(M))
        grid = (triton.cdiv(M, block_m), T * H)
        _action_norm_rope_1d_fwd_kernel[grid](
            x, cos, sin, out, rstd,
            sx_m, sx_t, sx_h, sx_d,
            so_m, so_t, so_h, so_d,
            cos.stride(0), cos.stride(1),
            M, T, H, eps,
            SAVE_RSTD=True, HEAD_DIM=D, HALF_D=D // 2, BLOCK_M=block_m,
            num_warps=4 if block_m >= 16 else 2,
        )
        ctx.save_for_backward(x, cos, sin, rstd)
        ctx.t_first = t_first
        return out

    @staticmethod
    def backward(ctx, do):
        x, cos, sin, rstd = ctx.saved_tensors
        t_first = ctx.t_first
        if t_first:
            T, M, H, D = x.shape
            dx = torch.empty((T, M, H, D), device=x.device, dtype=x.dtype)
            sdo_m, sdo_t, sdo_h, sdo_d = do.stride(1), do.stride(0), do.stride(2), do.stride(3)
            sx_m, sx_t, sx_h, sx_d = x.stride(1), x.stride(0), x.stride(2), x.stride(3)
            sdx_m, sdx_t, sdx_h, sdx_d = dx.stride(1), dx.stride(0), dx.stride(2), dx.stride(3)
        else:
            M, T, H, D = x.shape
            dx = torch.empty((M, T, H, D), device=x.device, dtype=x.dtype)
            sdo_m, sdo_t, sdo_h, sdo_d = do.stride(0), do.stride(1), do.stride(2), do.stride(3)
            sx_m, sx_t, sx_h, sx_d = x.stride(0), x.stride(1), x.stride(2), x.stride(3)
            sdx_m, sdx_t, sdx_h, sdx_d = dx.stride(0), dx.stride(1), dx.stride(2), dx.stride(3)
        block_m = 32 if M >= 32 else max(1, triton.next_power_of_2(M))
        grid = (triton.cdiv(M, block_m), T * H)
        _action_norm_rope_1d_bwd_kernel[grid](
            do, x, cos, sin, rstd, dx,
            sdo_m, sdo_t, sdo_h, sdo_d,
            sx_m, sx_t, sx_h, sx_d,
            sdx_m, sdx_t, sdx_h, sdx_d,
            cos.stride(0), cos.stride(1),
            M, T, H,
            HEAD_DIM=D, HALF_D=D // 2, BLOCK_M=block_m,
            num_warps=4 if block_m >= 16 else 2,
        )
        return dx, None, None, None, None


def fused_action_norm_rope_1d(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float = 1e-6, t_first: bool = False
) -> torch.Tensor:
    if torch.is_grad_enabled() and x.requires_grad:
        return _FusedActionNormRope1DFn.apply(x, cos, sin, eps, t_first)
    if t_first:
        T, M, H, D = x.shape
        out = torch.empty((T, M, H, D), device=x.device, dtype=x.dtype)
        sx_m, sx_t, sx_h, sx_d = x.stride(1), x.stride(0), x.stride(2), x.stride(3)
        so_m, so_t, so_h, so_d = out.stride(1), out.stride(0), out.stride(2), out.stride(3)
    else:
        M, T, H, D = x.shape
        out = torch.empty((M, T, H, D), device=x.device, dtype=x.dtype)
        sx_m, sx_t, sx_h, sx_d = x.stride(0), x.stride(1), x.stride(2), x.stride(3)
        so_m, so_t, so_h, so_d = out.stride(0), out.stride(1), out.stride(2), out.stride(3)
    block_m = 32 if M >= 32 else max(1, triton.next_power_of_2(M))
    grid = (triton.cdiv(M, block_m), T * H)
    _action_norm_rope_1d_fwd_kernel[grid](
        x, cos, sin, out, out,
        sx_m, sx_t, sx_h, sx_d,
        so_m, so_t, so_h, so_d,
        cos.stride(0), cos.stride(1),
        M, T, H, eps,
        SAVE_RSTD=False, HEAD_DIM=D, HALF_D=D // 2, BLOCK_M=block_m,
        num_warps=4 if block_m >= 16 else 2,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Fused WanRMSNorm (for cross-attention norm_q / norm_k)
# ---------------------------------------------------------------------------

@triton.jit
def _rms_norm_fwd_kernel(
    X_ptr, W_ptr, Y_ptr, RSTD_ptr,
    sx_row, sy_row,
    N_ROWS, C,
    eps,
    SAVE_RSTD: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N_ROWS:
        return
    offs_c = tl.arange(0, BLOCK_C)
    mask = offs_c < C
    x = tl.load(X_ptr + row * sx_row + offs_c, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / C
    rstd = tl.rsqrt(var + eps)
    if SAVE_RSTD:
        tl.store(RSTD_ptr + row, rstd)
    w = tl.load(W_ptr + offs_c, mask=mask, other=1.0).to(tl.float32)
    y = ((x * rstd).to(Y_ptr.dtype.element_ty).to(tl.float32) * w).to(Y_ptr.dtype.element_ty)
    tl.store(Y_ptr + row * sy_row + offs_c, y, mask=mask)


@triton.jit
def _rms_norm_bwd_kernel(
    DY_ptr, X_ptr, W_ptr, RSTD_ptr, DX_ptr, DW_PART_ptr,
    sdy_row, sx_row, sdx_row,
    N_ROWS, C,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * ROWS_PER_PROG
    row_end = tl.minimum(row_start + ROWS_PER_PROG, N_ROWS)
    offs_c = tl.arange(0, BLOCK_C)
    mask = offs_c < C
    w = tl.load(W_ptr + offs_c, mask=mask, other=1.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    inv_c = 1.0 / C
    for row in range(row_start, row_end):
        x = tl.load(X_ptr + row * sx_row + offs_c, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + row * sdy_row + offs_c, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD_ptr + row)
        x_hat = x * rstd
        dw_acc += dy * x_hat.to(X_ptr.dtype.element_ty).to(tl.float32)
        dy_w = tl.where(mask, dy * w, 0.0)
        dot = tl.sum(dy_w * x_hat, axis=0) * inv_c
        dx = rstd * (dy_w - x_hat * dot)
        tl.store(DX_ptr + row * sdx_row + offs_c, dx.to(DX_ptr.dtype.element_ty), mask=mask)
    tl.store(DW_PART_ptr + pid * C + offs_c, dw_acc, mask=mask)


class _FusedWanRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        orig_shape = x.shape
        C = orig_shape[-1]
        x2 = x.reshape(-1, C)
        if x2.stride(1) != 1:
            x2 = x2.contiguous()
        N = x2.shape[0]
        y2 = torch.empty((N, C), device=x.device, dtype=x.dtype)
        rstd = torch.empty((N,), device=x.device, dtype=torch.float32)
        block_c = triton.next_power_of_2(C)
        _rms_norm_fwd_kernel[(N,)](
            x2, weight, y2, rstd,
            x2.stride(0), y2.stride(0),
            N, C, eps,
            SAVE_RSTD=True, BLOCK_C=block_c, num_warps=8,
        )
        ctx.save_for_backward(x2, weight, rstd)
        ctx.orig_shape = orig_shape
        return y2.view(orig_shape)

    @staticmethod
    def backward(ctx, dy):
        x2, weight, rstd = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        N, C = x2.shape
        dy2 = dy.reshape(N, C)
        if dy2.stride(1) != 1:
            dy2 = dy2.contiguous()
        dx2 = torch.empty((N, C), device=x2.device, dtype=x2.dtype)
        block_c = triton.next_power_of_2(C)
        rows_per_prog = max(1, min(64, triton.cdiv(N, 156)))
        n_progs = triton.cdiv(N, rows_per_prog)
        dw_part = torch.empty((n_progs, C), device=x2.device, dtype=torch.float32)
        _rms_norm_bwd_kernel[(n_progs,)](
            dy2, x2, weight, rstd, dx2, dw_part,
            dy2.stride(0), x2.stride(0), dx2.stride(0),
            N, C, ROWS_PER_PROG=rows_per_prog, BLOCK_C=block_c, num_warps=8,
        )
        dw = dw_part.sum(dim=0).to(weight.dtype)
        return dx2.view(orig_shape), dw, None


def fused_wan_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_shape = x.shape
    C = orig_shape[-1]
    N = x.numel() // C
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        if N < 4096:
            return (x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)).type_as(x) * weight
        return _FusedWanRMSNormFn.apply(x, weight, eps)
    x2 = x.reshape(N, C)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    out_dtype = torch.promote_types(x.dtype, weight.dtype)
    y2 = torch.empty((N, C), device=x.device, dtype=out_dtype)
    block_c = triton.next_power_of_2(C)
    _rms_norm_fwd_kernel[(N,)](
        x2, weight, y2, y2,
        x2.stride(0), y2.stride(0),
        N, C, eps,
        SAVE_RSTD=False, BLOCK_C=block_c, num_warps=8,
    )
    return y2.view(orig_shape)


# ---------------------------------------------------------------------------
# 4. Fused AdaLN LayerNorm: LayerNorm(x, no affine) * (1 + scale) + shift
# ---------------------------------------------------------------------------

@triton.jit
def _adaln_ln_fwd_kernel(
    X_ptr, SCALE_ptr, SHIFT_ptr, Y_ptr, MEAN_ptr, RSTD_ptr,
    sx_row, sy_row, ss_g, sh_g,
    N_ROWS, L_PER_G, C,
    eps,
    SAVE_STATS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N_ROWS:
        return
    g = row // L_PER_G
    offs_c = tl.arange(0, BLOCK_C)
    mask = offs_c < C

    x = tl.load(X_ptr + row * sx_row + offs_c, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / C
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / C
    rstd = tl.rsqrt(var + eps)
    if SAVE_STATS:
        tl.store(MEAN_ptr + row, mean)
        tl.store(RSTD_ptr + row, rstd)

    x_hat = (xc * rstd).to(Y_ptr.dtype.element_ty).to(tl.float32)
    sc = tl.load(SCALE_ptr + g * ss_g + offs_c, mask=mask, other=0.0).to(tl.float32)
    sh = tl.load(SHIFT_ptr + g * sh_g + offs_c, mask=mask, other=0.0).to(tl.float32)
    y = x_hat * (1.0 + sc) + sh
    tl.store(Y_ptr + row * sy_row + offs_c, y.to(Y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _adaln_ln_bwd_kernel(
    DY_ptr, X_ptr, SCALE_ptr, MEAN_ptr, RSTD_ptr,
    DX_ptr, DSC_PART_ptr, DSH_PART_ptr,
    sdy_row, sx_row, sdx_row, ss_g,
    G, L_PER_G, C,
    CHUNKS_PER_G: tl.constexpr,
    ROWS_PER_CHUNK: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    g = pid // CHUNKS_PER_G
    chunk = pid % CHUNKS_PER_G
    local_start = chunk * ROWS_PER_CHUNK
    local_end = tl.minimum(local_start + ROWS_PER_CHUNK, L_PER_G)

    offs_c = tl.arange(0, BLOCK_C)
    mask = offs_c < C
    sc = tl.load(SCALE_ptr + g * ss_g + offs_c, mask=mask, other=0.0).to(tl.float32)
    one_plus_sc = 1.0 + sc

    dsc_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    dsh_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    inv_c = 1.0 / C

    base_row = g * L_PER_G
    for loc in range(local_start, local_end):
        row = base_row + loc
        x = tl.load(X_ptr + row * sx_row + offs_c, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + row * sdy_row + offs_c, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(MEAN_ptr + row)
        rstd = tl.load(RSTD_ptr + row)

        x_hat = tl.where(mask, (x - mean) * rstd, 0.0)
        dsc_acc += dy * x_hat.to(X_ptr.dtype.element_ty).to(tl.float32)
        dsh_acc += dy

        dy_hat = tl.where(mask, dy * one_plus_sc, 0.0)
        sum_dy = tl.sum(dy_hat, axis=0) * inv_c
        sum_dy_xhat = tl.sum(dy_hat * x_hat, axis=0) * inv_c
        dx = rstd * (dy_hat - sum_dy - x_hat * sum_dy_xhat)
        tl.store(DX_ptr + row * sdx_row + offs_c, dx.to(DX_ptr.dtype.element_ty), mask=mask)

    tl.store(DSC_PART_ptr + pid * C + offs_c, dsc_acc, mask=mask)
    tl.store(DSH_PART_ptr + pid * C + offs_c, dsh_acc, mask=mask)


class _FusedAdaLNFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, shift, eps, num_frames):
        B, L, C = x.shape
        G = B * num_frames
        L_per_g = L // num_frames
        N = B * L
        x2 = x.reshape(N, C)
        if x2.stride(1) != 1:
            x2 = x2.contiguous()
        sc2 = _as_2d_rows(scale, G, C)
        sh2 = _as_2d_rows(shift, G, C)
        y2 = torch.empty((N, C), device=x.device, dtype=x.dtype)
        mean = torch.empty((N,), device=x.device, dtype=torch.float32)
        rstd = torch.empty((N,), device=x.device, dtype=torch.float32)
        block_c = triton.next_power_of_2(C)
        _adaln_ln_fwd_kernel[(N,)](
            x2, sc2, sh2, y2, mean, rstd,
            x2.stride(0), y2.stride(0), sc2.stride(0), sh2.stride(0),
            N, L_per_g, C, eps,
            SAVE_STATS=True, BLOCK_C=block_c, num_warps=8,
        )
        ctx.save_for_backward(x2, sc2, mean, rstd)
        ctx.meta = (B, L, C, G, L_per_g, scale.shape, scale.dtype, shift.shape, shift.dtype)
        return y2.view(B, L, C)

    @staticmethod
    def backward(ctx, dy):
        x2, sc2, mean, rstd = ctx.saved_tensors
        B, L, C, G, L_per_g, sc_shape, sc_dtype, sh_shape, sh_dtype = ctx.meta
        N = B * L
        dy2 = dy.reshape(N, C)
        if dy2.stride(1) != 1:
            dy2 = dy2.contiguous()
        dx2 = torch.empty((N, C), device=x2.device, dtype=x2.dtype)
        block_c = triton.next_power_of_2(C)
        target_chunks = max(1, triton.cdiv(156, G))
        rows_per_chunk = max(1, triton.cdiv(L_per_g, target_chunks))
        chunks_per_g = triton.cdiv(L_per_g, rows_per_chunk)
        dsc_part = torch.empty((G, chunks_per_g, C), device=x2.device, dtype=torch.float32)
        dsh_part = torch.empty((G, chunks_per_g, C), device=x2.device, dtype=torch.float32)
        _adaln_ln_bwd_kernel[(G * chunks_per_g,)](
            dy2, x2, sc2, mean, rstd,
            dx2, dsc_part, dsh_part,
            dy2.stride(0), x2.stride(0), dx2.stride(0), sc2.stride(0),
            G, L_per_g, C,
            CHUNKS_PER_G=chunks_per_g, ROWS_PER_CHUNK=rows_per_chunk, BLOCK_C=block_c,
            num_warps=8,
        )
        dsc = dsc_part.sum(dim=1).to(sc_dtype).view(sc_shape)
        dsh = dsh_part.sum(dim=1).to(sh_dtype).view(sh_shape)
        return dx2.view(B, L, C), dsc, dsh, None, None


def fused_adaln_layernorm(
    x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-6, num_frames: int = 1
) -> torch.Tensor:
    B, L, C = x.shape
    N = B * L
    out_dtype = torch.promote_types(x.dtype, torch.promote_types(scale.dtype, shift.dtype))
    if torch.is_grad_enabled() and (x.requires_grad or scale.requires_grad or shift.requires_grad):
        if N < 4096 or out_dtype != x.dtype:
            ln = torch.nn.functional.layer_norm(x, (C,), None, None, eps).type_as(x)
            if num_frames == 1:
                return ln * (1 + scale) + shift
            return (ln.unflatten(1, (num_frames, L // num_frames)) * (1 + scale) + shift).flatten(1, 2)
        return _FusedAdaLNFn.apply(x, scale, shift, eps, num_frames)
    G = B * num_frames
    L_per_g = L // num_frames
    x2 = x.reshape(N, C)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    sc2 = _as_2d_rows(scale, G, C)
    sh2 = _as_2d_rows(shift, G, C)
    y2 = torch.empty((N, C), device=x.device, dtype=out_dtype)
    block_c = triton.next_power_of_2(C)
    _adaln_ln_fwd_kernel[(N,)](
        x2, sc2, sh2, y2, y2, y2,
        x2.stride(0), y2.stride(0), sc2.stride(0), sh2.stride(0),
        N, L_per_g, C, eps,
        SAVE_STATS=False, BLOCK_C=block_c, num_warps=8,
    )
    return y2.view(B, L, C)


# ---------------------------------------------------------------------------
# 5. Fused Gated Residual Add: out = x + y * gate
# ---------------------------------------------------------------------------

@triton.jit
def _gated_res_fwd_kernel(
    X_ptr, Y_ptr, GATE_ptr, OUT_ptr,
    sx_row, sy_row, so_row, sg_g,
    N_ROWS, L_PER_G, C,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = rows < N_ROWS
    gs = rows // L_PER_G
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    mask = mask_m[:, None] & mask_c[None, :]

    x = tl.load(X_ptr + rows[:, None] * sx_row + offs_c[None, :], mask=mask, other=0.0).to(tl.float32)
    y = tl.load(Y_ptr + rows[:, None] * sy_row + offs_c[None, :], mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(GATE_ptr + gs[:, None] * sg_g + offs_c[None, :], mask=mask, other=0.0).to(tl.float32)
    out = x + y * gate
    tl.store(OUT_ptr + rows[:, None] * so_row + offs_c[None, :], out.to(OUT_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _gated_res_bwd_kernel(
    DOUT_ptr, Y_ptr, GATE_ptr, DY_ptr, DG_PART_ptr,
    sdo_row, sy_row, sdy_row, sg_g,
    G, L_PER_G, C,
    CHUNKS_PER_G: tl.constexpr,
    ROWS_PER_CHUNK: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    g = pid // CHUNKS_PER_G
    chunk = pid % CHUNKS_PER_G
    local_start = chunk * ROWS_PER_CHUNK
    local_end = tl.minimum(local_start + ROWS_PER_CHUNK, L_PER_G)

    offs_c = tl.arange(0, BLOCK_C)
    mask = offs_c < C
    gate = tl.load(GATE_ptr + g * sg_g + offs_c, mask=mask, other=0.0).to(tl.float32)
    dg_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

    base_row = g * L_PER_G
    for loc in range(local_start, local_end):
        row = base_row + loc
        dout = tl.load(DOUT_ptr + row * sdo_row + offs_c, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(Y_ptr + row * sy_row + offs_c, mask=mask, other=0.0).to(tl.float32)
        dg_acc += dout * y
        dy = dout * gate
        tl.store(DY_ptr + row * sdy_row + offs_c, dy.to(DY_ptr.dtype.element_ty), mask=mask)

    tl.store(DG_PART_ptr + pid * C + offs_c, dg_acc, mask=mask)


class _FusedGatedResFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, gate, num_frames):
        B, L, C = x.shape
        G = B * num_frames
        L_per_g = L // num_frames
        N = B * L
        x2 = x.reshape(N, C)
        y2 = y.reshape(N, C)
        if x2.stride(1) != 1:
            x2 = x2.contiguous()
        if y2.stride(1) != 1:
            y2 = y2.contiguous()
        g2 = _as_2d_rows(gate, G, C)
        out2 = torch.empty((N, C), device=x.device, dtype=x.dtype)
        block_c = triton.next_power_of_2(C)
        block_m = 4
        _gated_res_fwd_kernel[(triton.cdiv(N, block_m),)](
            x2, y2, g2, out2,
            x2.stride(0), y2.stride(0), out2.stride(0), g2.stride(0),
            N, L_per_g, C,
            BLOCK_M=block_m, BLOCK_C=block_c, num_warps=8,
        )
        ctx.save_for_backward(y2, g2)
        ctx.meta = (B, L, C, G, L_per_g, gate.shape, gate.dtype)
        return out2.view(B, L, C)

    @staticmethod
    def backward(ctx, dout):
        y2, g2 = ctx.saved_tensors
        B, L, C, G, L_per_g, g_shape, g_dtype = ctx.meta
        N = B * L
        dout2 = dout.reshape(N, C)
        if dout2.stride(1) != 1:
            dout2 = dout2.contiguous()
        dy2 = torch.empty((N, C), device=y2.device, dtype=y2.dtype)
        block_c = triton.next_power_of_2(C)
        target_chunks = max(1, triton.cdiv(156, G))
        rows_per_chunk = max(1, triton.cdiv(L_per_g, target_chunks))
        chunks_per_g = triton.cdiv(L_per_g, rows_per_chunk)
        dg_part = torch.empty((G, chunks_per_g, C), device=y2.device, dtype=torch.float32)
        _gated_res_bwd_kernel[(G * chunks_per_g,)](
            dout2, y2, g2, dy2, dg_part,
            dout2.stride(0), y2.stride(0), dy2.stride(0), g2.stride(0),
            G, L_per_g, C,
            CHUNKS_PER_G=chunks_per_g, ROWS_PER_CHUNK=rows_per_chunk, BLOCK_C=block_c,
            num_warps=8,
        )
        dg = dg_part.sum(dim=1).to(g_dtype).view(g_shape)
        return dout, dy2.view(B, L, C), dg, None


def fused_gated_residual(
    x: torch.Tensor, y: torch.Tensor, gate: torch.Tensor, num_frames: int = 1
) -> torch.Tensor:
    B, L, C = x.shape
    N = B * L
    out_dtype = torch.promote_types(x.dtype, torch.promote_types(y.dtype, gate.dtype))
    if torch.is_grad_enabled() and (x.requires_grad or y.requires_grad or gate.requires_grad):
        if N < 4096 or out_dtype != x.dtype:
            if num_frames == 1:
                return x + y * gate
            return x + (y.unflatten(1, (num_frames, L // num_frames)) * gate).flatten(1, 2)
        return _FusedGatedResFn.apply(x, y, gate, num_frames)
    G = B * num_frames
    L_per_g = L // num_frames
    x2 = x.reshape(N, C)
    y2 = y.reshape(N, C)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    if y2.stride(1) != 1:
        y2 = y2.contiguous()
    g2 = _as_2d_rows(gate, G, C)
    out2 = torch.empty((N, C), device=x.device, dtype=out_dtype)
    block_c = triton.next_power_of_2(C)
    block_m = 4
    _gated_res_fwd_kernel[(triton.cdiv(N, block_m),)](
        x2, y2, g2, out2,
        x2.stride(0), y2.stride(0), out2.stride(0), g2.stride(0),
        N, L_per_g, C,
        BLOCK_M=block_m, BLOCK_C=block_c, num_warps=8,
    )
    return out2.view(B, L, C)


# ---------------------------------------------------------------------------
# 6. Fused WanVAE 5D CL3D RMS_norm + SiLU + Causal Temporal Pad / Tail Copy
# ---------------------------------------------------------------------------

@triton.jit
def _vae_rms_silu_cl3d_kernel(
    X_ptr, G_ptr, B_ptr, TAIL_ptr, OUT_ptr,
    N_SPATIAL, T_IN, T_LEFT, T_TAIL, C,
    scale,
    HAS_BIAS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Operates on channels_last_3d [1, C, T, H, W] where C is the contiguous inner dim.
    # Grid = (N_SPATIAL * (T_LEFT + T_IN + T_TAIL),)
    pid = tl.program_id(0)
    t_out = pid // N_SPATIAL
    sp = pid % N_SPATIAL
    offs_c = tl.arange(0, BLOCK_C)
    mask = offs_c < C
    out_ptr = OUT_ptr + pid * C + offs_c
    if t_out < T_LEFT:
        tl.store(out_ptr, tl.zeros((BLOCK_C,), dtype=OUT_ptr.dtype.element_ty), mask=mask)
        return
    t_rel = t_out - T_LEFT
    if t_rel >= T_IN:
        val = tl.load(TAIL_ptr + sp * C + offs_c, mask=mask, other=0.0)
        tl.store(out_ptr, val, mask=mask)
        return
    x = tl.load(X_ptr + (t_rel * N_SPATIAL + sp) * C + offs_c, mask=mask, other=0.0).to(tl.float32)
    inv_norm = 1.0 / tl.maximum(tl.sqrt(tl.sum(x * x, axis=0)), 1e-12)
    g = tl.load(G_ptr + offs_c, mask=mask, other=1.0).to(tl.float32)
    # Match WanVAE RMS_norm intermediate dtype roundings: F.normalize(x) * scale * gamma + bias -> SiLU
    y = (x * inv_norm).to(OUT_ptr.dtype.element_ty).to(tl.float32)
    y = (y * scale).to(OUT_ptr.dtype.element_ty).to(tl.float32)
    y = (y * g).to(OUT_ptr.dtype.element_ty).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(B_ptr + offs_c, mask=mask, other=0.0).to(tl.float32)
        y = (y + b).to(OUT_ptr.dtype.element_ty).to(tl.float32)
    y = y * tl.sigmoid(y)
    tl.store(out_ptr, y.to(OUT_ptr.dtype.element_ty), mask=mask)


def vae_rms_silu_pad_cl3d(
    x_cl: torch.Tensor,
    rms_mod,
    t_left: int = 2,
    tail_1f_cl: torch.Tensor = None,
    t_tail: int = 0,
) -> torch.Tensor:
    """Fused RMS_norm + SiLU + causal left zero-pad + steady-state tail copy on CL3D [1, C, T, H, W]."""
    _, C, T, H, W = x_cl.shape
    T_out = t_left + T + t_tail
    out = torch.empty(
        (1, C, T_out, H, W),
        device=x_cl.device,
        dtype=x_cl.dtype,
        memory_format=torch.channels_last_3d,
    )
    g = getattr(rms_mod, "_flat_gamma_cache", None)
    if g is None or g.device != x_cl.device or g.dtype != rms_mod.gamma.dtype:
        g = rms_mod.gamma.reshape(C).contiguous()
        rms_mod._flat_gamma_cache = g
    has_bias = isinstance(rms_mod.bias, torch.Tensor)
    if has_bias:
        b = getattr(rms_mod, "_flat_bias_cache", None)
        if b is None or b.device != x_cl.device or b.dtype != rms_mod.bias.dtype:
            b = rms_mod.bias.reshape(C).contiguous()
            rms_mod._flat_bias_cache = b
    else:
        b = g
    tail_ptr = tail_1f_cl if (t_tail > 0 and tail_1f_cl is not None) else x_cl
    block_c = triton.next_power_of_2(C)
    _vae_rms_silu_cl3d_kernel[(T_out * H * W,)](
        x_cl, g, b, tail_ptr, out,
        H * W, T, t_left, t_tail, C,
        float(rms_mod.scale),
        HAS_BIAS=has_bias, BLOCK_C=block_c,
        num_warps=4 if block_c <= 256 else 8,
    )
    return out
