"""Triton INT8 KV-cache quantization and fused FlashDecoding kernels.

Supports arbitrary power-of-2 head dimensions (64, 128, 256) and GQA ratios
for Llama2-based text encoders (Qwen3, Qwen3-VL, Qwen2.5, Llama 3, Mistral 3)
where ComfyUI's built-in Int8DecodeCache is restricted to head_dim=256.

Zero ComfyUI imports — pure PyTorch + Triton.
"""
import math
import torch

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:
    @triton.jit
    def _int8_kv_write_prefill_kernel(
        xk_ptr, xv_ptr,
        kq_ptr, ks_ptr,
        vq_ptr, vs_ptr,
        # xk/xv strides: [B, S, H_kv, D]
        sxk_b, sxk_s, sxk_h, sxk_d,
        sxv_b, sxv_s, sxv_h, sxv_d,
        # kq/vq strides: [B, cap, H_kv, D]
        skq_b, skq_s, skq_h, skq_d,
        svq_b, svq_s, svq_h, svq_d,
        # ks/vs strides: [B, cap, H_kv]
        sks_b, sks_s, sks_h,
        svs_b, svs_s, svs_h,
        seq_len,
        H_KV: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_bs = tl.program_id(0)
        pid_h = tl.program_id(1)
        b = pid_bs // seq_len
        s = pid_bs % seq_len

        offs_d = tl.arange(0, HEAD_DIM)
        k_val = tl.load(xk_ptr + b * sxk_b + s * sxk_s + pid_h * sxk_h + offs_d * sxk_d).to(tl.float32)
        v_val = tl.load(xv_ptr + b * sxv_b + s * sxv_s + pid_h * sxv_h + offs_d * sxv_d).to(tl.float32)

        k_absmax = tl.max(tl.abs(k_val), axis=0)
        v_absmax = tl.max(tl.abs(v_val), axis=0)
        k_scale = tl.maximum(k_absmax, 1e-8) / 127.0
        v_scale = tl.maximum(v_absmax, 1e-8) / 127.0

        k_q = tl.extra.cuda.libdevice.rint(k_val / k_scale)
        v_q = tl.extra.cuda.libdevice.rint(v_val / v_scale)
        k_q = tl.maximum(tl.minimum(k_q, 127.0), -127.0).to(tl.int8)
        v_q = tl.maximum(tl.minimum(v_q, 127.0), -127.0).to(tl.int8)

        tl.store(kq_ptr + b * skq_b + s * skq_s + pid_h * skq_h + offs_d * skq_d, k_q)
        tl.store(vq_ptr + b * svq_b + s * svq_s + pid_h * svq_h + offs_d * svq_d, v_q)
        tl.store(ks_ptr + b * sks_b + s * sks_s + pid_h * sks_h, k_scale.to(tl.float16))
        tl.store(vs_ptr + b * svs_b + s * svs_s + pid_h * svs_h, v_scale.to(tl.float16))

    @triton.jit
    def _int8_kv_write_decode_kernel(
        xk_ptr, xv_ptr,
        kq_ptr, ks_ptr,
        vq_ptr, vs_ptr,
        pos_ptr,
        sxk_b, sxk_h, sxk_d,
        sxv_b, sxv_h, sxv_d,
        skq_b, skq_s, skq_h, skq_d,
        svq_b, svq_s, svq_h, svq_d,
        sks_b, sks_s, sks_h,
        svs_b, svs_s, svs_h,
        HEAD_DIM: tl.constexpr,
    ):
        b = tl.program_id(0)
        pid_h = tl.program_id(1)
        pos = tl.load(pos_ptr + b).to(tl.int64)

        offs_d = tl.arange(0, HEAD_DIM)
        k_val = tl.load(xk_ptr + b * sxk_b + pid_h * sxk_h + offs_d * sxk_d).to(tl.float32)
        v_val = tl.load(xv_ptr + b * sxv_b + pid_h * sxv_h + offs_d * sxv_d).to(tl.float32)

        k_absmax = tl.max(tl.abs(k_val), axis=0)
        v_absmax = tl.max(tl.abs(v_val), axis=0)
        k_scale = tl.maximum(k_absmax, 1e-8) / 127.0
        v_scale = tl.maximum(v_absmax, 1e-8) / 127.0

        k_q = tl.extra.cuda.libdevice.rint(k_val / k_scale)
        v_q = tl.extra.cuda.libdevice.rint(v_val / v_scale)
        k_q = tl.maximum(tl.minimum(k_q, 127.0), -127.0).to(tl.int8)
        v_q = tl.maximum(tl.minimum(v_q, 127.0), -127.0).to(tl.int8)

        tl.store(kq_ptr + b * skq_b + pos * skq_s + pid_h * skq_h + offs_d * skq_d, k_q)
        tl.store(vq_ptr + b * svq_b + pos * svq_s + pid_h * svq_h + offs_d * svq_d, v_q)
        tl.store(ks_ptr + b * sks_b + pos * sks_s + pid_h * sks_h, k_scale.to(tl.float16))
        tl.store(vs_ptr + b * svs_b + pos * svs_s + pid_h * svs_h, v_scale.to(tl.float16))

    @triton.jit
    def _int8_flash_decode_stage1_kernel(
        q_ptr,
        kq_ptr, ks_ptr,
        vq_ptr, vs_ptr,
        seqlen_ptr,
        mid_o_ptr, mid_lse_ptr,
        sq_b, sq_h, sq_d,
        skq_b, skq_s, skq_h, skq_d,
        svq_b, svq_s, svq_h, svq_d,
        sks_b, sks_s, sks_h,
        svs_b, svs_s, svs_h,
        smo_bh, smo_sp, smo_d,
        sml_bh, sml_sp,
        sm_scale,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        GQA_PAD: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        pid_bkv = tl.program_id(0)
        pid_sp = tl.program_id(1)
        b = pid_bkv // H_KV
        h_kv = pid_bkv % H_KV
        h_q_start = h_kv * GQA_GROUP
        bh_start = b * H_Q + h_q_start

        seq_len = tl.load(seqlen_ptr + b).to(tl.int32)
        num_blocks = (seq_len + BLOCK_N - 1) // BLOCK_N
        blocks_per_split = (num_blocks + NUM_SPLITS - 1) // NUM_SPLITS
        n_start = pid_sp * blocks_per_split * BLOCK_N
        n_end = tl.minimum(seq_len, (pid_sp + 1) * blocks_per_split * BLOCK_N)

        offs_g = tl.arange(0, GQA_PAD)
        mask_g = offs_g < GQA_GROUP
        offs_d = tl.arange(0, HEAD_DIM)

        if n_start >= n_end:
            tl.store(
                mid_lse_ptr + (bh_start + offs_g) * sml_bh + pid_sp * sml_sp,
                tl.full((GQA_PAD,), -1.0e38, dtype=tl.float32),
                mask=mask_g,
            )
            return

        # Load all Q heads in this GQA group once in FP16 for Tensor Core tl.dot.
        q_ptrs = q_ptr + b * sq_b + (h_q_start + offs_g[:, None]) * sq_h + offs_d[None, :] * sq_d
        q = tl.load(q_ptrs, mask=mask_g[:, None], other=0.0).to(tl.float16)

        m_i = tl.full((GQA_PAD,), -1.0e38, dtype=tl.float32)
        l_i = tl.zeros((GQA_PAD,), dtype=tl.float32)
        acc = tl.zeros((GQA_PAD, HEAD_DIM), dtype=tl.float32)

        k_base = kq_ptr + b * skq_b + h_kv * skq_h
        v_base = vq_ptr + b * svq_b + h_kv * svq_h
        ks_base = ks_ptr + b * sks_b + h_kv * sks_h
        vs_base = vs_ptr + b * svs_b + h_kv * svs_h

        cur = n_start
        while cur < n_end:
            offs_n = cur + tl.arange(0, BLOCK_N)
            mask_n = offs_n < n_end

            # INT8 [-127, 127] converts losslessly to FP16; load K transposed for tl.dot(q, k_t).
            k_t = tl.load(
                k_base + offs_n[None, :] * skq_s + offs_d[:, None] * skq_d,
                mask=mask_n[None, :],
                other=0,
            ).to(tl.float16)
            ks = tl.load(ks_base + offs_n * sks_s, mask=mask_n, other=0.0).to(tl.float32)

            qk = tl.dot(q, k_t, out_dtype=tl.float32) * (ks[None, :] * sm_scale)
            qk = tl.where(mask_n[None, :], qk, -1.0e38)

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(mask_n[None, :], tl.exp(qk - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            v_tile = tl.load(
                v_base + offs_n[:, None] * svq_s + offs_d[None, :] * svq_d,
                mask=mask_n[:, None],
                other=0,
            ).to(tl.float16)
            vs = tl.load(vs_base + offs_n * svs_s, mask=mask_n, other=0.0).to(tl.float32)

            # Rescale vs by tile max so p * (vs / vs_max) stays in [0, 1] without FP16 underflow.
            vs_max = tl.maximum(tl.max(vs, axis=0), 1e-12)
            pv_w = (p * (vs / vs_max)[None, :]).to(tl.float16)
            acc = acc * alpha[:, None] + tl.dot(pv_w, v_tile, out_dtype=tl.float32) * vs_max
            m_i = m_new
            cur += BLOCK_N

        out = acc / tl.maximum(l_i[:, None], 1e-12)
        lse = m_i + tl.log(tl.maximum(l_i, 1e-12))
        tl.store(mid_lse_ptr + (bh_start + offs_g) * sml_bh + pid_sp * sml_sp, lse, mask=mask_g)
        tl.store(
            mid_o_ptr + (bh_start + offs_g[:, None]) * smo_bh + pid_sp * smo_sp + offs_d[None, :] * smo_d,
            out,
            mask=mask_g[:, None],
        )

    @triton.jit
    def _int8_flash_decode_reduce_kernel(
        mid_o_ptr, mid_lse_ptr, out_ptr,
        smo_bh, smo_sp, smo_d,
        sml_bh, sml_sp,
        so_b, so_h, so_d,
        H_Q: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        b = pid_bh // H_Q
        h_q = pid_bh % H_Q

        offs_sp = tl.arange(0, NUM_SPLITS)
        offs_d = tl.arange(0, HEAD_DIM)

        lse = tl.load(mid_lse_ptr + pid_bh * sml_bh + offs_sp * sml_sp)
        valid = lse > -1.0e30
        lse_max = tl.max(tl.where(valid, lse, -1.0e38), axis=0)
        w = tl.where(valid, tl.exp(lse - lse_max), 0.0)
        w_norm = w / tl.maximum(tl.sum(w, axis=0), 1e-12)

        mid_o = tl.load(
            mid_o_ptr + pid_bh * smo_bh + offs_sp[:, None] * smo_sp + offs_d[None, :] * smo_d,
            mask=valid[:, None],
            other=0.0,
        )
        out = tl.sum(mid_o * w_norm[:, None], axis=0)
        tl.store(out_ptr + b * so_b + h_q * so_h + offs_d * so_d, out.to(out_ptr.dtype.element_ty))


def int8_kv_available(device: torch.device | None = None, dtype: torch.dtype | None = None) -> bool:
    if not TRITON_AVAILABLE or not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    # Stage-1 Tensor Core tl.dot casts Q to FP16; keep FP32-only GPUs on ComfyUI's native FP32 KV path.
    if dtype is not None and dtype not in (torch.bfloat16, torch.float16):
        return False
    return True


def int8_kv_write_prefill(
    xk: torch.Tensor,
    xv: torch.Tensor,
    key_q: torch.Tensor,
    key_scale: torch.Tensor,
    val_q: torch.Tensor,
    val_scale: torch.Tensor,
) -> None:
    """Quantize and write prefill K/V [B, S, H_kv, D] into [B, cap, H_kv, D] int8 cache."""
    b, s, h_kv, head_dim = xk.shape
    if s == 0:
        return
    grid = (b * s, h_kv)
    _int8_kv_write_prefill_kernel[grid](
        xk, xv,
        key_q, key_scale,
        val_q, val_scale,
        xk.stride(0), xk.stride(1), xk.stride(2), xk.stride(3),
        xv.stride(0), xv.stride(1), xv.stride(2), xv.stride(3),
        key_q.stride(0), key_q.stride(1), key_q.stride(2), key_q.stride(3),
        val_q.stride(0), val_q.stride(1), val_q.stride(2), val_q.stride(3),
        key_scale.stride(0), key_scale.stride(1), key_scale.stride(2),
        val_scale.stride(0), val_scale.stride(1), val_scale.stride(2),
        s,
        H_KV=h_kv,
        HEAD_DIM=head_dim,
        num_warps=2 if head_dim <= 128 else 4,
    )


def int8_kv_write_decode(
    xk: torch.Tensor,
    xv: torch.Tensor,
    key_q: torch.Tensor,
    key_scale: torch.Tensor,
    val_q: torch.Tensor,
    val_scale: torch.Tensor,
    position: torch.Tensor,
) -> None:
    """CUDA-graphable single-token INT8 K/V quantize + write at device `position`."""
    b, _s, h_kv, head_dim = xk.shape
    grid = (b, h_kv)
    _int8_kv_write_decode_kernel[grid](
        xk, xv,
        key_q, key_scale,
        val_q, val_scale,
        position,
        xk.stride(0), xk.stride(2), xk.stride(3),
        xv.stride(0), xv.stride(2), xv.stride(3),
        key_q.stride(0), key_q.stride(1), key_q.stride(2), key_q.stride(3),
        val_q.stride(0), val_q.stride(1), val_q.stride(2), val_q.stride(3),
        key_scale.stride(0), key_scale.stride(1), key_scale.stride(2),
        val_scale.stride(0), val_scale.stride(1), val_scale.stride(2),
        HEAD_DIM=head_dim,
        num_warps=2 if head_dim <= 128 else 4,
    )


def int8_flash_decode(
    xq: torch.Tensor,
    key_q: torch.Tensor,
    key_scale: torch.Tensor,
    val_q: torch.Tensor,
    val_scale: torch.Tensor,
    seqlen: torch.Tensor,
) -> torch.Tensor:
    """CUDA-graphable GQA-grouped Split-K INT8 FlashDecoding for xq [B, 1, H_q, D]."""
    b, _s, h_q, head_dim = xq.shape
    capacity = key_q.shape[1]
    h_kv = key_q.shape[2]
    if h_q % h_kv != 0:
        raise ValueError(f"int8_flash_decode requires num_heads ({h_q}) divisible by num_kv_heads ({h_kv})")
    gqa_group = h_q // h_kv
    gqa_pad = max(16, 1 << (gqa_group - 1).bit_length())
    block_n = 64 if head_dim <= 128 else 32
    # Fixed per-capacity split count keeps grid/buffers constant across CUDA graph replays.
    if capacity <= 512:
        num_splits = 8
    elif b * h_kv <= 4:
        num_splits = 32
    else:
        num_splits = 16

    mid_o = torch.empty((b * h_q, num_splits, head_dim), device=xq.device, dtype=torch.float32)
    mid_lse = torch.empty((b * h_q, num_splits), device=xq.device, dtype=torch.float32)
    out = torch.empty_like(xq)
    sm_scale = 1.0 / math.sqrt(head_dim)

    _int8_flash_decode_stage1_kernel[(b * h_kv, num_splits)](
        xq,
        key_q, key_scale,
        val_q, val_scale,
        seqlen,
        mid_o, mid_lse,
        xq.stride(0), xq.stride(2), xq.stride(3),
        key_q.stride(0), key_q.stride(1), key_q.stride(2), key_q.stride(3),
        val_q.stride(0), val_q.stride(1), val_q.stride(2), val_q.stride(3),
        key_scale.stride(0), key_scale.stride(1), key_scale.stride(2),
        val_scale.stride(0), val_scale.stride(1), val_scale.stride(2),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1),
        sm_scale,
        H_Q=h_q,
        H_KV=h_kv,
        GQA_GROUP=gqa_group,
        GQA_PAD=gqa_pad,
        HEAD_DIM=head_dim,
        BLOCK_N=block_n,
        NUM_SPLITS=num_splits,
        num_warps=4,
    )
    _int8_flash_decode_reduce_kernel[(b * h_q,)](
        mid_o, mid_lse, out,
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1),
        out.stride(0), out.stride(2), out.stride(3),
        H_Q=h_q,
        HEAD_DIM=head_dim,
        NUM_SPLITS=num_splits,
        num_warps=2,
    )
    return out
