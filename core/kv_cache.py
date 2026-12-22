"""INT8 KVCacheModel support for Llama2-based GGUF text encoders.

Patches ComfyUI's Llama2_ / LlamaAttention instances (per-model, no core edits)
so general LLMs (Qwen3, Qwen3-VL, Qwen2.5, Llama 3, Mistral 3) get:
  1. Dynamic VRAM KVCacheModel management (like Qwen 3.5 / Gemma 4).
  2. Symmetric per-token per-head INT8 KV cache (~51% of BF16 VRAM) with
     CUDA-graphable Triton FlashDecoding for head_dim in (64, 128, 256).

NOTE: This patches ComfyUI core Llama2_ / LlamaAttention behavior per loaded
GGUF CLIP instance. Revisit or remove if ComfyUI core extends Int8FixedKVCache
and KVCacheModel to Llama2_ / head_dim=128 in the future.
"""
from dataclasses import dataclass
import torch

from comfy.text_encoders.llama import FixedKV, KVCacheModel, apply_rope
from ..kernels.int8_kv import (
    int8_kv_available,
    int8_kv_write_prefill,
    int8_kv_write_decode,
    int8_flash_decode,
)


@dataclass
class GGUFInt8KVCache(FixedKV):
    """FixedKV subclass storing INT8 keys/values + FP16 per-token-head scales.

    Registered with ComfyUI's KVCacheModel via state_tensors() so Dynamic VRAM
    stages and manages the KV cache identically to Qwen 3.5 / Gemma 4.
    """
    key_scale: torch.Tensor = None
    value_scale: torch.Tensor = None
    pad_offset: torch.Tensor = None
    is_first_layer: bool = False

    def state_tensors(self):
        return {
            "key": (self, "key"),
            "value": (self, "value"),
            "key_scale": (self, "key_scale"),
            "value_scale": (self, "value_scale"),
        }

    def prepare(self, num_tokens):
        # NOTE: Llama2_.forward calls `past_kv.prepare(seq_len)` on every layer
        # for FixedKV subclasses (outside CUDA graph capture). Only layer 0
        # updates the shared GPU position/seqlen counters, using self.index
        # minus per-batch prefill pad_offset so it is idempotent, rollback-safe,
        # and preserves compacted valid lengths for padded batched prompts.
        if self.is_first_layer:
            self.position.fill_(self.index)
            self.position.sub_(self.pad_offset)
            self.seqlen.fill_(self.index + num_tokens)
            self.seqlen.sub_(self.pad_offset)


def _patch_llama_attention_for_int8_kv(attn):
    """Wrap LlamaAttention.forward to handle GGUFInt8KVCache while leaving
    Text Encoding (past_key_value=None) and regular FixedKV completely untouched."""
    orig_forward = attn.forward

    def _int8_kv_forward(
        hidden_states,
        attention_mask=None,
        freqs_cis=None,
        optimized_attention=None,
        past_key_value=None,
        sliding_window=None,
    ):
        if not isinstance(past_key_value, GGUFInt8KVCache):
            return orig_forward(
                hidden_states,
                attention_mask=attention_mask,
                freqs_cis=freqs_cis,
                optimized_attention=optimized_attention,
                past_key_value=past_key_value,
                sliding_window=sliding_window,
            )

        batch_size, seq_length, _ = hidden_states.shape

        if attn.merged_qkv:
            xq, xk, xv = attn.qkv_proj(hidden_states).split((attn.inner_size, attn.kv_size, attn.kv_size), dim=-1)
        else:
            qkv = attn.combined_qkv.forward(hidden_states)
            if qkv is NotImplemented:
                xq = attn.q_proj(hidden_states)
                xk = attn.k_proj(hidden_states)
                xv = attn.v_proj(hidden_states)
            else:
                xq, xk, xv = qkv.split((attn.inner_size, attn.kv_size, attn.kv_size), dim=-1)

        xq = xq.view(batch_size, seq_length, attn.num_heads, attn.head_dim).transpose(1, 2)
        xk = xk.view(batch_size, seq_length, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
        xv = xv.view(batch_size, seq_length, attn.num_kv_heads, attn.head_dim).transpose(1, 2)

        if attn.q_norm is not None:
            xq = attn.q_norm(xq)
        if attn.k_norm is not None:
            xk = attn.k_norm(xk)

        xq, xk = apply_rope(xq, xk, freqs_cis=freqs_cis)

        # Transpose to [B, S, H, D] for INT8 KV write / decode.
        xq_bshd = xq.transpose(1, 2)
        xk_bshd = xk.transpose(1, 2)
        xv_bshd = xv.transpose(1, 2)

        if seq_length == 1 and past_key_value.index > 0:
            # CUDA-graphable INT8 decode path.
            int8_kv_write_decode(
                xk_bshd, xv_bshd,
                past_key_value.key, past_key_value.key_scale,
                past_key_value.value, past_key_value.value_scale,
                past_key_value.position,
            )
            output = int8_flash_decode(
                xq_bshd,
                past_key_value.key, past_key_value.key_scale,
                past_key_value.value, past_key_value.value_scale,
                past_key_value.seqlen,
            )
            return attn.o_proj(output.view(batch_size, seq_length, attn.inner_size)), past_key_value

        # Prefill path: quantize prompt K/V into INT8 cache, attend full-precision K/V.
        if past_key_value.index == 0:
            if attention_mask is None or attention_mask.ndim < 4:
                xk_write, xv_write = xk_bshd, xv_bshd
            else:
                valid = attention_mask[:, 0, -1, -seq_length:] == 0
                indices = torch.arange(seq_length, device=xk_bshd.device).expand(batch_size, -1)
                indices = indices.masked_fill(~valid, seq_length).sort(dim=1).values.clamp_max_(seq_length - 1)
                indices = indices.view(batch_size, seq_length, 1, 1).expand_as(xk_bshd)
                xk_write = xk_bshd.gather(1, indices)
                xv_write = xv_bshd.gather(1, indices)
                if past_key_value.is_first_layer:
                    valid_lens = valid.sum(dim=1)
                    past_key_value.pad_offset.copy_(seq_length - valid_lens)
                    past_key_value.seqlen.copy_(valid_lens)

            int8_kv_write_prefill(
                xk_write, xv_write,
                past_key_value.key, past_key_value.key_scale,
                past_key_value.value, past_key_value.value_scale,
            )
            gqa_kwargs = {"enable_gqa": True} if attn.num_heads != attn.num_kv_heads else {}
            output = optimized_attention(xq, xk, xv, attn.num_heads, mask=attention_mask, skip_reshape=True, **gqa_kwargs)
            return attn.o_proj(output), past_key_value

        # Multi-turn continuation prefill (index > 0, seq_length > 1): append into
        # cache slice [index : index + seq_length] and attend dequantized prefix + new tokens.
        start = past_key_value.index
        end = start + seq_length
        int8_kv_write_prefill(
            xk_bshd, xv_bshd,
            past_key_value.key[:, start:end], past_key_value.key_scale[:, start:end],
            past_key_value.value[:, start:end], past_key_value.value_scale[:, start:end],
        )
        k_prefix = (past_key_value.key[:, :start].to(xq.dtype) * past_key_value.key_scale[:, :start].to(xq.dtype).unsqueeze(-1)).transpose(1, 2)
        v_prefix = (past_key_value.value[:, :start].to(xq.dtype) * past_key_value.value_scale[:, :start].to(xq.dtype).unsqueeze(-1)).transpose(1, 2)
        xk_full = torch.cat((k_prefix, xk), dim=2)
        xv_full = torch.cat((v_prefix, xv), dim=2)
        gqa_kwargs = {"enable_gqa": True} if attn.num_heads != attn.num_kv_heads else {}
        output = optimized_attention(xq, xk_full, xv_full, attn.num_heads, mask=attention_mask, skip_reshape=True, **gqa_kwargs)
        return attn.o_proj(output), past_key_value

    attn.forward = _int8_kv_forward


def patch_llama_int8_kv_cache(cond_stage_model, enabled=True):
    """Enable or disable INT8 KVCacheModel on Llama2_-based GGUF text encoders.

    Idempotent: patching a model multiple times only toggles the enabled flag
    without double-wrapping methods. Skips models that already use their own
    KVCacheModel (e.g. Qwen 3.5, Gemma 4), sliding-window models (Gemma 2/3),
    and unsupported head dimensions.
    """
    import comfy.model_state
    import comfy.model_management
    from comfy.text_encoders.llama import Llama2_, BaseGenerate

    owner_by_transformer = {}
    for parent in cond_stage_model.modules():
        tr = getattr(parent, "transformer", None)
        if tr is not None:
            owner_by_transformer[id(tr)] = parent

    for m in cond_stage_model.modules():
        inner = getattr(m, "model", None)
        if inner is None or not isinstance(inner, Llama2_):
            continue
        cfg = getattr(inner, "config", None)
        if cfg is None or not getattr(inner, "fixed_kv", False):
            continue
        if getattr(cfg, "sliding_window", None) is not None:
            continue
        if cfg.head_dim not in (64, 128, 256):
            continue
        # Skip if outer model already overrides init_kv_cache (e.g. Qwen35_, Gemma4Base).
        if hasattr(m, "init_kv_cache") and m.init_kv_cache.__func__ is not BaseGenerate.init_kv_cache:
            continue

        if getattr(inner, "_gguf_int8_kv_patched", False):
            inner._gguf_int8_kv_enabled = enabled
            continue

        if not enabled:
            continue

        inner._gguf_int8_kv_patched = True
        inner._gguf_int8_kv_enabled = True

        # NOTE: SDClipModel.generate() stores `self.model_state` via set_clip_options()
        # but does not pass `model_state=` to `self.transformer.generate()` for Llama2_-based
        # encoders (only Qwen35 / Gemma4 subclasses forward it). Forward it here so
        # BaseGenerate.generate() can load KVCacheModel through Dynamic VRAM.
        if hasattr(m, "generate"):
            orig_generate = m.generate
            owner = owner_by_transformer.get(id(m))

            def _make_state_forwarding_generate(fallback_fn, clip_owner, model_inner):
                def _generate_with_state(*args, **kwargs):
                    if getattr(model_inner, "_gguf_int8_kv_enabled", False) and kwargs.get("model_state") is None:
                        st = getattr(clip_owner, "model_state", None) if clip_owner is not None else None
                        if st is None:
                            st = comfy.model_state.ModelState()
                            comfy.model_management.register_ephemeral_model(st)
                        kwargs["model_state"] = st
                    return fallback_fn(*args, **kwargs)
                return _generate_with_state

            m.generate = _make_state_forwarding_generate(orig_generate, owner, inner)

        orig_init_kv_cache = inner.init_kv_cache

        def _make_int8_init_kv_cache(model_inner, fallback_fn):
            def _int8_init_kv_cache(batch, capacity, device, dtype):
                if not (
                    getattr(model_inner, "_gguf_int8_kv_enabled", False)
                    and model_inner.fixed_kv
                    and int8_kv_available(device)
                ):
                    return fallback_fn(batch, capacity, device, dtype)
                # Shared GPU position/seqlen/pad_offset counters (same pattern as FixedKV).
                pos = torch.empty((batch,), device=device, dtype=torch.int64)
                seqlen = torch.zeros((batch,), device=device, dtype=torch.int32)
                pad_offset = torch.zeros((batch,), device=device, dtype=torch.int32)
                c = model_inner.config
                caches = []
                for layer_idx in range(c.num_hidden_layers):
                    key = torch.empty((batch, capacity, c.num_key_value_heads, c.head_dim), device="meta", dtype=torch.int8)
                    val = torch.empty((batch, capacity, c.num_key_value_heads, c.head_dim), device="meta", dtype=torch.int8)
                    ks = torch.empty((batch, capacity, c.num_key_value_heads), device="meta", dtype=torch.float16)
                    vs = torch.empty((batch, capacity, c.num_key_value_heads), device="meta", dtype=torch.float16)
                    caches.append(GGUFInt8KVCache(key, val, 0, pos, seqlen, ks, vs, pad_offset, is_first_layer=(layer_idx == 0)))
                return KVCacheModel(caches)
            return _int8_init_kv_cache

        inner.init_kv_cache = _make_int8_init_kv_cache(inner, orig_init_kv_cache)
        for layer in inner.layers:
            if hasattr(layer, "self_attn"):
                _patch_llama_attention_for_int8_kv(layer.self_attn)


def set_clip_kv_cache_dtype(cond_stage_model, dtype="default"):
    """Configure KV cache dtype on a loaded CLIP text encoder (`default` or `int8`).

    - `default`: no-op (or cleanly restores original behavior if previously set to `int8`).
    - `int8`:
      * Llama2_-based LLMs (Qwen3, Qwen3-VL, Qwen2.5, Llama 3, Mistral 3): enables our
        custom INT8 KVCacheModel + Triton FlashDecoding.
      * Models with native ComfyUI Int8FixedKVCache (Qwen 3.5): patches
        `kv_cache_type()` directly without requiring `--use-ck-attention`
        (leaving CLIPTextEncode untouched).
    """
    enable_int8 = (dtype == "int8")
    patch_llama_int8_kv_cache(cond_stage_model, enabled=enable_int8)

    # Also support models with ComfyUI's native kv_cache_type() (e.g. Qwen 3.5).
    # Patch kv_cache_type() directly rather than comfy_attention.method so
    # CLIPTextEncode (which never calls kv_cache_type) stays 100% no-op.
    from comfy.text_encoders.llama import Int8FixedKVCache
    from comfy_kitchen.int8_decode import is_available as int8_decode_is_available

    for m in cond_stage_model.modules():
        if not hasattr(m, "kv_cache_type"):
            continue
        if getattr(m, "_gguf_qwen35_kv_patched", False):
            m._gguf_qwen35_kv_int8 = enable_int8
            continue
        if not enable_int8:
            continue
        m._gguf_qwen35_kv_patched = True
        m._gguf_qwen35_kv_int8 = True
        orig_kv_cache_type = m.kv_cache_type

        def _make_kv_cache_type(mod, fallback_fn):
            def _kv_cache_type(device, dt):
                if (
                    getattr(mod, "_gguf_qwen35_kv_int8", False)
                    and dt == torch.bfloat16
                    and getattr(mod, "head_dim", None) == 256
                    and int8_decode_is_available(device)
                ):
                    return Int8FixedKVCache
                return fallback_fn(device, dt)
            return _kv_cache_type

        m.kv_cache_type = _make_kv_cache_type(m, orig_kv_cache_type)
