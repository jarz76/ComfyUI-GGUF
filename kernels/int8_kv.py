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
    def _int8_flash_decode_kernel(
        q_ptr,
        kq_ptr, ks_ptr,
        vq_ptr, vs_ptr,
        seqlen_ptr,
        out_ptr,
        sq_b, sq_h, sq_d,
        skq_b, skq_s, skq_h, skq_d,
        svq_b, svq_s, svq_h, svq_d,
        sks_b, sks_s, sks_h,
        svs_b, svs_s, svs_h,
        so_b, so_h, so_d,
        sm_scale,
        H_Q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // H_Q
        h_q = pid % H_Q
        h_kv = h_q // GQA_GROUP

        seq_len = tl.load(seqlen_ptr + b).to(tl.int32)
        offs_d = tl.arange(0, HEAD_DIM)

        q = tl.load(q_ptr + b * sq_b + h_q * sq_h + offs_d * sq_d).to(tl.float32) * sm_scale

        m_i = -1.0e38
        l_i = 0.0
        acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

        k_base = kq_ptr + b * skq_b + h_kv * skq_h
        v_base = vq_ptr + b * svq_b + h_kv * svq_h
        ks_base = ks_ptr + b * sks_b + h_kv * sks_h
        vs_base = vs_ptr + b * svs_b + h_kv * svs_h

        n_start = 0
        while n_start < seq_len:
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seq_len

            k_tile = tl.load(
                k_base + offs_n[:, None] * skq_s + offs_d[None, :] * skq_d,
                mask=mask_n[:, None],
                other=0,
            ).to(tl.float32)
            ks = tl.load(ks_base + offs_n * sks_s, mask=mask_n, other=0.0).to(tl.float32)

            qk = tl.sum(k_tile * q[None, :], axis=1) * ks
            qk = tl.where(mask_n, qk, -1.0e38)

            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new)
            p = tl.where(mask_n, p, 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=0)

            v_tile = tl.load(
                v_base + offs_n[:, None] * svq_s + offs_d[None, :] * svq_d,
                mask=mask_n[:, None],
                other=0,
            ).to(tl.float32)
            vs = tl.load(vs_base + offs_n * svs_s, mask=mask_n, other=0.0).to(tl.float32)

            pv_w = p * vs
            acc = acc * alpha + tl.sum(pv_w[:, None] * v_tile, axis=0)
            m_i = m_new
            n_start += BLOCK_N

        out = acc / tl.maximum(l_i, 1e-12)
        tl.store(out_ptr + b * so_b + h_q * so_h + offs_d * so_d, out.to(out_ptr.dtype.element_ty))


def int8_kv_available(device: torch.device | None = None) -> bool:
    if not TRITON_AVAILABLE or not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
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
    """CUDA-graphable fused INT8 FlashDecoding for xq [B, 1, H_q, D]."""
    b, _s, h_q, head_dim = xq.shape
    h_kv = key_q.shape[2]
    gqa_group = h_q // h_kv
    out = torch.empty_like(xq)
    sm_scale = 1.0 / math.sqrt(head_dim)
    block_n = 64 if head_dim <= 128 else 32
    grid = (b * h_q,)
    _int8_flash_decode_kernel[grid](
        xq,
        key_q, key_scale,
        val_q, val_scale,
        seqlen,
        out,
        xq.stride(0), xq.stride(2), xq.stride(3),
        key_q.stride(0), key_q.stride(1), key_q.stride(2), key_q.stride(3),
        val_q.stride(0), val_q.stride(1), val_q.stride(2), val_q.stride(3),
        key_scale.stride(0), key_scale.stride(1), key_scale.stride(2),
        val_scale.stride(0), val_scale.stride(1), val_scale.stride(2),
        out.stride(0), out.stride(2), out.stride(3),
        sm_scale,
        H_Q=h_q,
        GQA_GROUP=gqa_group,
        HEAD_DIM=head_dim,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out
