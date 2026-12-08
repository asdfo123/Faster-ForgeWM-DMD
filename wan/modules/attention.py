# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import os
import torch

try:
    import flash_attn_interface
    _HAS_FA3_MODULE = True

    def is_hopper_gpu():
        if not torch.cuda.is_available():
            return False
        device_name = torch.cuda.get_device_name(0).lower()
        return "h100" in device_name or "hopper" in device_name
    FLASH_ATTN_3_AVAILABLE = is_hopper_gpu()
except ModuleNotFoundError:
    _HAS_FA3_MODULE = False
    FLASH_ATTN_3_AVAILABLE = False

_SM90_FA3_CACHE = None
_FA3_H20_STATS = {"direct_hits": 0, "varlen_hits": 0}


def _use_sm90_fa3():
    global _SM90_FA3_CACHE
    if not _HAS_FA3_MODULE or os.environ.get("FORGEWM_DMD_OPT_FA3_H20", "0") != "1":
        return False
    if _SM90_FA3_CACHE is None:
        _SM90_FA3_CACHE = torch.cuda.is_available() and (torch.cuda.get_device_capability(0)[0] == 9)
    return _SM90_FA3_CACHE

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

# FLASH_ATTN_3_AVAILABLE = False

import warnings

__all__ = [
    'flash_attention',
    'attention',
]


def flash_attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    version=None,
):
    """
    q:              [B, Lq, Nq, C1].
    k:              [B, Lk, Nk, C1].
    v:              [B, Lk, Nk, C2]. Nq must be divisible by Nk.
    q_lens:         [B].
    k_lens:         [B].
    dropout_p:      float. Dropout probability.
    softmax_scale:  float. The scaling of QK^T before applying softmax.
    causal:         bool. Whether to apply causal attention mask.
    window_size:    (left right). If not (-1, -1), apply sliding window local attention.
    deterministic:  bool. If True, slightly slower and uses more memory.
    dtype:          torch.dtype. Apply when dtype of q/k/v is not float16/bfloat16.
    """
    half_dtypes = (torch.float16, torch.bfloat16)
    assert dtype in half_dtypes
    assert q.device.type == 'cuda' and q.size(-1) <= 256

    # params
    b, lq, lk, out_dtype = q.size(0), q.size(1), k.size(1), q.dtype

    def half(x):
        return x if x.dtype in half_dtypes else x.to(dtype)

    use_fa3 = (version is None or version == 3) and (FLASH_ATTN_3_AVAILABLE or _use_sm90_fa3())

    # Fast path: direct FA3 flash_attn_func without cu_seqlens allocation/cumsum when
    # sequences are uniform length (the common case for WanSelfAttention, WanI2VCrossAttention,
    # and CausalWanSelfAttention).
    if use_fa3 and _use_sm90_fa3() and dropout_p == 0.0 and window_size == (-1, -1):
        uniform_q = (q_lens is None)
        uniform_k = (k_lens is None) or (b == 1 and (not k_lens.is_cuda) and int(k_lens[0]) == lk)
        if uniform_q and uniform_k:
            v_h = half(v)
            q_h = half(q)
            k_h = half(k)
            if q_h.dtype != v_h.dtype:
                q_h = q_h.to(v_h.dtype)
            if k_h.dtype != v_h.dtype:
                k_h = k_h.to(v_h.dtype)
            if q_scale is not None:
                q_h = q_h * q_scale
            det = deterministic or torch.are_deterministic_algorithms_enabled()
            res = flash_attn_interface.flash_attn_func(
                q_h, k_h, v_h,
                softmax_scale=softmax_scale,
                causal=causal,
                deterministic=det,
            )
            _FA3_H20_STATS["direct_hits"] += 1
            x = res[0] if isinstance(res, tuple) else res
            return x if x.dtype == out_dtype else x.type(out_dtype)

    # preprocess query
    if q_lens is None:
        q = half(q.flatten(0, 1))
        q_lens = torch.tensor(
            [lq] * b, dtype=torch.int32).to(
                device=q.device, non_blocking=True)
    else:
        q = half(torch.cat([u[:v] for u, v in zip(q, q_lens)]))

    # preprocess key, value
    if k_lens is None:
        k = half(k.flatten(0, 1))
        v = half(v.flatten(0, 1))
        k_lens = torch.tensor(
            [lk] * b, dtype=torch.int32).to(
                device=k.device, non_blocking=True)
    else:
        k = half(torch.cat([u[:v] for u, v in zip(k, k_lens)]))
        v = half(torch.cat([u[:v] for u, v in zip(v, k_lens)]))

    q = q.to(v.dtype)
    k = k.to(v.dtype)

    if q_scale is not None:
        q = q * q_scale

    if version is not None and version == 3 and not use_fa3:
        warnings.warn(
            'Flash attention 3 is not available, use flash attention 2 instead.'
        )

    # apply attention
    if use_fa3:
        # Note: dropout_p, window_size are not supported in FA3 now.
        det = deterministic or torch.are_deterministic_algorithms_enabled()
        res = flash_attn_interface.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            cu_seqlens_k=torch.cat([k_lens.new_zeros([1]), k_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            max_seqlen_q=lq,
            max_seqlen_k=lk,
            softmax_scale=softmax_scale,
            causal=causal,
            deterministic=det)
        _FA3_H20_STATS["varlen_hits"] += 1
        x = (res[0] if isinstance(res, tuple) else res).unflatten(0, (b, lq))
    else:
        assert FLASH_ATTN_2_AVAILABLE
        x = flash_attn.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            cu_seqlens_k=torch.cat([k_lens.new_zeros([1]), k_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            max_seqlen_q=lq,
            max_seqlen_k=lk,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            deterministic=deterministic).unflatten(0, (b, lq))

    # output
    return x.type(out_dtype)


def attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    fa_version=None,
):
    if FLASH_ATTN_2_AVAILABLE or FLASH_ATTN_3_AVAILABLE:
        return flash_attention(
            q=q,
            k=k,
            v=v,
            q_lens=q_lens,
            k_lens=k_lens,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            q_scale=q_scale,
            causal=causal,
            window_size=window_size,
            deterministic=deterministic,
            dtype=dtype,
            version=fa_version,
        )
    else:
        if q_lens is not None or k_lens is not None:
            warnings.warn(
                'Padding mask is disabled when using scaled_dot_product_attention. It can have a significant impact on performance.'
            )
        attn_mask = None

        q = q.transpose(1, 2).to(dtype)
        k = k.transpose(1, 2).to(dtype)
        v = v.transpose(1, 2).to(dtype)

        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=causal, dropout_p=dropout_p)

        out = out.transpose(1, 2).contiguous()
        return out
