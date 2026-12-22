"""INT8 KV cache support for GGUF text encoders (branch-local per CLIP).

Installs one-time, opt-in hooks on ComfyUI's Llama2_ / LlamaAttention (and
Qwen 3.5's `kv_cache_type`) without core edits. The active KV cache dtype is
scoped via ContextVar inside a per-CLIP `generate()` wrapper so parallel
branches from the same CLIPLoaderGGUF stay completely isolated and
CLIPTextEncode (which never calls `generate()`) remains 100% untouched.

For Llama2-based LLMs (Qwen3, Qwen3-VL, Qwen2.5, Llama 3, Mistral 3):
  1. Small fresh single-turn caches (<= 1024 tokens and <= 96 MiB, no external
     `state`) allocate plain GPU-resident GGUFInt8KVCache tensors to avoid
     per-call KVCacheModel Dynamic VRAM staging overhead (~0.35 s).
  2. Larger caches or stateful multi-turn calls wrap GGUFInt8KVCache in
     ComfyUI's KVCacheModel for Dynamic VRAM paging and state persistence.
  3. Symmetric per-token per-head INT8 KV (~51% of BF16 VRAM) with
     CUDA-graphable GQA-grouped Tensor Core Split-K FlashDecoding.

NOTE: This patches ComfyUI core Llama2_ / LlamaAttention behavior per loaded
GGUF CLIP instance. Revisit or remove if ComfyUI core extends Int8FixedKVCache
and KVCacheModel to Llama2_ / head_dim=128 in the future.
"""
import contextvars
import logging
from dataclasses import dataclass
import torch

from comfy.text_encoders.llama import FixedKV, KVCacheModel, apply_rope
from ..kernels.int8_kv import (
    int8_kv_available,
    int8_kv_write_prefill,
    int8_kv_write_decode,
    int8_flash_decode,
)

# Call-scoped active KV cache mode (prevents leaking across cloned CLIP branches).
_ACTIVE_KV_DTYPE = contextvars.ContextVar("_gguf_kv_cache_dtype", default="default")
_ACTIVE_KV_EPHEMERAL = contextvars.ContextVar("_gguf_kv_cache_ephemeral", default=False)

# Thresholds for bypassing KVCacheModel staging on fresh single-turn calls
# (safe with CUDA graphs because BaseGenerate.generate() drops captured graphs
# in its `finally: cleanup_prefetch_queues()` before the plain cache is freed).
_PLAIN_INT8_KV_MAX_CAP = 1024
_PLAIN_INT8_KV_MAX_BYTES = 96 * 1024 * 1024
_PLAIN_INT8_KV_MED_MAX_CAP = 4096
_PLAIN_INT8_KV_MED_MAX_BYTES = 384 * 1024 * 1024
_PLAIN_INT8_KV_MIN_FREE_HEADROOM = 512 * 1024 * 1024


@dataclass
class GGUFInt8KVCache(FixedKV):
    """FixedKV subclass storing INT8 keys/values + FP16 per-token-head scales.

    Works both as a plain GPU-resident list (for small fresh single-turn calls)
    and registered with ComfyUI's KVCacheModel via state_tensors() for Dynamic
    VRAM staging and stateful multi-turn persistence.
    """
    key_scale: torch.Tensor = None
    value_scale: torch.Tensor = None
    pad_offset: torch.Tensor = None
    is_first_layer: bool = False
    has_padding: bool = False

    def state_tensors(self):
        return {
            "key": (self, "key"),
            "value": (self, "value"),
            "key_scale": (self, "key_scale"),
            "value_scale": (self, "value_scale"),
        }

    def checkpoint_state(self):
        state = {"index": self.index, "has_padding": self.has_padding}
        if self.is_first_layer and self.pad_offset is not None:
            state["pad_offset"] = self.pad_offset.tolist()
        return state

    def restore_state(self, state):
        self.index = state["index"]
        self.has_padding = bool(state.get("has_padding", False))
        saved_pad = state.get("pad_offset")
        if self.is_first_layer and saved_pad is not None and self.pad_offset is not None:
            self.pad_offset.copy_(torch.tensor(saved_pad, device=self.pad_offset.device, dtype=self.pad_offset.dtype))
            self.seqlen.fill_(self.index)
            self.seqlen.sub_(self.pad_offset)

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
                past_key_value.has_padding = False
            else:
                valid = attention_mask[:, 0, -1, -seq_length:] == 0
                indices = torch.arange(seq_length, device=xk_bshd.device).expand(batch_size, -1)
                indices = indices.masked_fill(~valid, seq_length).sort(dim=1).values.clamp_max_(seq_length - 1)
                indices = indices.view(batch_size, seq_length, 1, 1).expand_as(xk_bshd)
                xk_write = xk_bshd.gather(1, indices)
                xv_write = xv_bshd.gather(1, indices)
                valid_lens = valid.sum(dim=1)
                if past_key_value.is_first_layer:
                    past_key_value.pad_offset.copy_(seq_length - valid_lens)
                    past_key_value.seqlen.copy_(valid_lens)
                past_key_value.has_padding = bool((valid_lens != seq_length).any().item())

            int8_kv_write_prefill(
                xk_write, xv_write,
                past_key_value.key, past_key_value.key_scale,
                past_key_value.value, past_key_value.value_scale,
            )
            gqa_kwargs = {"enable_gqa": True} if attn.num_heads != attn.num_kv_heads else {}
            output = optimized_attention(xq, xk, xv, attn.num_heads, mask=attention_mask, skip_reshape=True, **gqa_kwargs)
            return attn.o_proj(output), past_key_value

        # Multi-turn continuation prefill (index > 0, seq_length > 1): reject padded
        # continuation rather than silently writing into / attending stale slots.
        has_new_pad = (
            attention_mask is not None
            and attention_mask.ndim >= 4
            and bool((attention_mask[:, 0, -1, -seq_length:] != 0).any().item())
        )
        if past_key_value.has_padding or has_new_pad:
            raise NotImplementedError(
                "ComfyUI-GGUF: Padded batched multi-turn continuation is not supported with "
                "GGUF KV Cache (int8). Use dtype='default' (BF16) for padded multi-turn batches."
            )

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
        mask_cont = attention_mask
        if mask_cont is not None and mask_cont.ndim >= 2 and mask_cont.shape[-2] == end and seq_length < end:
            mask_cont = mask_cont[..., -seq_length:, :]
        gqa_kwargs = {"enable_gqa": True} if attn.num_heads != attn.num_kv_heads else {}
        output = optimized_attention(xq, xk_full, xv_full, attn.num_heads, mask=mask_cont, skip_reshape=True, **gqa_kwargs)
        return attn.o_proj(output), past_key_value

    attn.forward = _int8_kv_forward


def _install_llama_int8_kv_hooks(cond_stage_model):
    """Install one-time, ContextVar-gated INT8 KV hooks on Llama2_-based encoders.

    Hooks stay dormant whenever `_ACTIVE_KV_DTYPE.get() != 'int8'`, so other
    CLIP branches sharing the same `cond_stage_model` remain 100% unaffected.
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
        if cfg.num_attention_heads % cfg.num_key_value_heads != 0:
            continue
        # Skip if outer model already overrides init_kv_cache (e.g. Qwen35_, Gemma4Base).
        if hasattr(m, "init_kv_cache") and m.init_kv_cache.__func__ is not BaseGenerate.init_kv_cache:
            continue
        if getattr(inner, "_gguf_int8_kv_patched", False):
            continue

        inner._gguf_int8_kv_patched = True

        # NOTE: SDClipModel.generate() stores `self.model_state` via set_clip_options()
        # but does not pass `model_state=` to `self.transformer.generate()` for Llama2_-based
        # encoders (only Qwen35 / Gemma4 subclasses forward it). Forward it here so
        # BaseGenerate.generate() can load KVCacheModel through Dynamic VRAM when needed.
        if hasattr(m, "generate"):
            orig_generate = m.generate
            owner = owner_by_transformer.get(id(m))

            def _make_state_forwarding_generate(fallback_fn, clip_owner):
                def _generate_with_state(*args, **kwargs):
                    if _ACTIVE_KV_DTYPE.get() == "int8" and kwargs.get("model_state") is None:
                        st = getattr(clip_owner, "model_state", None) if clip_owner is not None else None
                        if st is None:
                            st = comfy.model_state.ModelState()
                            comfy.model_management.register_ephemeral_model(st)
                        kwargs["model_state"] = st
                    return fallback_fn(*args, **kwargs)
                return _generate_with_state

            m.generate = _make_state_forwarding_generate(orig_generate, owner)

        if hasattr(m, "cache_capacity"):
            orig_cache_capacity = m.cache_capacity

            def _make_stateful_cache_capacity(fallback_fn):
                def _cache_capacity(needed, state):
                    # Mirror Qwen35_.cache_capacity for stateful multi-turn calls so
                    # ModelState.load sees fixed tensor geometry across turns.
                    if _ACTIVE_KV_DTYPE.get() == "int8" and not _ACTIVE_KV_EPHEMERAL.get():
                        capacity = state.get("capacity", (needed + 4095) // 4096 * 4096)
                        if needed > capacity:
                            raise ValueError(f"The saved cache holds {capacity} tokens but this generation needs {needed}")
                        return capacity
                    return fallback_fn(needed, state)
                return _cache_capacity

            m.cache_capacity = _make_stateful_cache_capacity(orig_cache_capacity)

        orig_init_kv_cache = inner.init_kv_cache

        def _make_int8_init_kv_cache(model_inner, fallback_fn):
            def _int8_init_kv_cache(batch, capacity, device, dtype):
                if not (
                    _ACTIVE_KV_DTYPE.get() == "int8"
                    and model_inner.fixed_kv
                    and int8_kv_available(device, dtype)
                ):
                    return fallback_fn(batch, capacity, device, dtype)

                ephemeral = _ACTIVE_KV_EPHEMERAL.get()
                # Stateful multi-turn INT8 KV only supports B=1; raise explicitly rather
                # than falling back to a plain BF16 cache that would silently drop `state`.
                if batch > 1 and not ephemeral:
                    raise NotImplementedError(
                        "ComfyUI-GGUF: Stateful multi-turn INT8 KV cache only supports batch size 1. "
                        "Use dtype='default' (BF16) for batched stateful generation."
                    )

                pos = torch.empty((batch,), device=device, dtype=torch.int64)
                seqlen = torch.zeros((batch,), device=device, dtype=torch.int32)
                pad_offset = torch.zeros((batch,), device=device, dtype=torch.int32)
                c = model_inner.config

                # Plain GPU-resident caches for fresh single-turn calls skip
                # KVCacheModel Dynamic VRAM staging (~0.35 s per generate() call).
                # Small caches (<=1024 tok & <=96 MiB) always use plain tensors;
                # medium caches (<=4096 tok & <=384 MiB) use plain tensors only when
                # >=512 MiB of free VRAM remains after the cache allocation.
                kv_bytes = c.num_hidden_layers * batch * capacity * c.num_key_value_heads * (2 * c.head_dim + 4)
                use_plain_device = False
                if ephemeral:
                    if capacity <= _PLAIN_INT8_KV_MAX_CAP and kv_bytes <= _PLAIN_INT8_KV_MAX_BYTES:
                        use_plain_device = True
                    elif capacity <= _PLAIN_INT8_KV_MED_MAX_CAP and kv_bytes <= _PLAIN_INT8_KV_MED_MAX_BYTES:
                        free_mem = comfy.model_management.get_free_memory(device)
                        use_plain_device = free_mem >= (kv_bytes + _PLAIN_INT8_KV_MIN_FREE_HEADROOM)
                tensor_device = device if use_plain_device else "meta"

                caches = []
                for layer_idx in range(c.num_hidden_layers):
                    key = torch.empty((batch, capacity, c.num_key_value_heads, c.head_dim), device=tensor_device, dtype=torch.int8)
                    val = torch.empty((batch, capacity, c.num_key_value_heads, c.head_dim), device=tensor_device, dtype=torch.int8)
                    ks = torch.empty((batch, capacity, c.num_key_value_heads), device=tensor_device, dtype=torch.float16)
                    vs = torch.empty((batch, capacity, c.num_key_value_heads), device=tensor_device, dtype=torch.float16)
                    caches.append(GGUFInt8KVCache(key, val, 0, pos, seqlen, ks, vs, pad_offset, is_first_layer=(layer_idx == 0)))
                return caches if use_plain_device else KVCacheModel(caches)
            return _int8_init_kv_cache

        inner.init_kv_cache = _make_int8_init_kv_cache(inner, orig_init_kv_cache)
        for layer in inner.layers:
            if hasattr(layer, "self_attn"):
                _patch_llama_attention_for_int8_kv(layer.self_attn)


def _install_qwen35_int8_kv_hooks(cond_stage_model):
    """Install one-time, ContextVar-gated hook on models exposing native `kv_cache_type()`
    (e.g. Qwen 3.5) without touching `comfy_attention.method` or CLIPTextEncode."""
    from comfy.text_encoders.llama import Int8FixedKVCache
    from comfy_kitchen.int8_decode import is_available as int8_decode_is_available

    for m in cond_stage_model.modules():
        if not hasattr(m, "kv_cache_type") or getattr(m, "_gguf_qwen35_kv_patched", False):
            continue
        m._gguf_qwen35_kv_patched = True
        orig_kv_cache_type = m.kv_cache_type

        def _make_kv_cache_type(mod, fallback_fn):
            def _kv_cache_type(device, dt):
                if (
                    _ACTIVE_KV_DTYPE.get() == "int8"
                    and dt == torch.bfloat16
                    and getattr(mod, "head_dim", None) == 256
                    and int8_decode_is_available(device)
                ):
                    return Int8FixedKVCache
                return fallback_fn(device, dt)
            return _kv_cache_type

        m.kv_cache_type = _make_kv_cache_type(m, orig_kv_cache_type)


def _bind_clip_kv_cache_dtype(clip_obj, dtype):
    """Attach branch-local `generate()` and `clone()` wrappers onto a CLIP instance."""
    base_generate = getattr(clip_obj, "_gguf_kv_base_generate", clip_obj.generate)
    base_clone = getattr(clip_obj, "_gguf_kv_base_clone", clip_obj.clone)
    clip_obj._gguf_kv_base_generate = base_generate
    clip_obj._gguf_kv_base_clone = base_clone
    clip_obj._gguf_kv_cache_dtype = dtype

    def _kv_generate(*args, **kwargs):
        # CLIP.generate(..., state=None) has `state` as keyword or positional index 11.
        ext_state = kwargs.get("state", args[11] if len(args) > 11 else None)
        tok_dt = _ACTIVE_KV_DTYPE.set(dtype)
        tok_ep = _ACTIVE_KV_EPHEMERAL.set(ext_state is None)
        try:
            return base_generate(*args, **kwargs)
        finally:
            _ACTIVE_KV_EPHEMERAL.reset(tok_ep)
            _ACTIVE_KV_DTYPE.reset(tok_dt)

    def _kv_clone(*args, **kwargs):
        cloned = base_clone(*args, **kwargs)
        if dtype != "default":
            _bind_clip_kv_cache_dtype(cloned, dtype)
        return cloned

    clip_obj.generate = _kv_generate
    clip_obj.clone = _kv_clone
    return clip_obj


def apply_clip_kv_cache_dtype(clip, dtype="default"):
    """Return a CLIP configured with branch-local KV cache dtype (`default` or `int8`).

    - `default`: pure no-op when input CLIP is already `default`; if chained after
      an `int8` node, returns a clone scoped back to `default` without affecting
      the upstream `int8` branch.
    - `int8`: installs dormant one-time hooks on `cond_stage_model` and returns a
      cloned CLIP whose `generate()` activates INT8 KV cache only for its own calls.
    """
    current = getattr(clip, "_gguf_kv_cache_dtype", "default")
    if dtype == "default" and current == "default":
        return clip

    if dtype == "int8":
        if getattr(clip.cond_stage_model, "_is_tts_model", False) or (
            hasattr(clip.cond_stage_model, "generate_turns") and not hasattr(clip.cond_stage_model, "generate")
        ):
            logging.warning(
                "ComfyUI-GGUF: GGUF KV Cache (int8) is only supported for Text Generate LLMs "
                "(not TTS models such as %s); leaving CLIP unchanged.",
                type(clip.cond_stage_model).__name__,
            )
            return clip
        _install_llama_int8_kv_hooks(clip.cond_stage_model)
        _install_qwen35_int8_kv_hooks(clip.cond_stage_model)

    clip_out = clip.clone()
    return _bind_clip_kv_cache_dtype(clip_out, dtype)
