# ComfyUI-GGUF Fork — Engineering Notes & Optimization Roadmap

This fork focuses on making **GGUF Text Encoders (TE)** fast, memory-efficient, and reliable in modern ComfyUI — without modifying ComfyUI core or adding external dependencies.

**Package layout:** `__init__.py` + `nodes.py` at root; pure math/GPU kernels in `kernels/` (`dequant.py`, `triton_dequant.py`, `cuda_gemv.py`, `int8_kv.py`); ComfyUI integration in `core/` (`ops.py`, `loader.py`, `kv_cache.py`).

> **Why Text Encoders?** For multi-step DiTs, ComfyUI's native `int8` / `fp8` / `nvfp4` Tensor Core ops + `comfy_aimdo` dynamic VRAM already outperform pure-PyTorch GGUF dequantization. For **Text Encoders** (single forward pass per prompt, cached across runs), GGUF remains valuable for 4–6 bit disk/RAM/VRAM savings and day-1 ecosystem availability (Qwen3, UMT5-XXL, Gemma 2/3, Mistral 3) — once loading and memory bottlenecks are removed.

---

## Completed Optimizations

### 1. Fast GGUF Header Parsing (`loader.py`)
- **Cause:** `gguf.GGUFReader(path)` eagerly parses every metadata array in pure Python, allocating a numpy memmap slice per element. On modern LLM text encoders (e.g. Qwen3 with 151,936 tokens + 151,936 token types + 151,387 merges = **455k+ entries**; UMT5/Gemma with **256k–262k tokens**), opening the file took **6–12 seconds** even though ComfyUI discards those tokenizer arrays for most models.
- **Fix:** Added `FastGGUFReader(gguf.GGUFReader)` in `loader.py`:
  - Skips arrays with `> 64` items using O(1) byte jumps for scalar arrays and a tight `struct.unpack_from` loop over `memoryview` for string arrays.
  - Updated `get_list_field()` to lazily decode skipped arrays directly from `memoryview` only when a tokenizer loader (UMT5, Mistral, Gemma 2/3) actually requests them (~0.08s instead of ~6s).
- **Result:** `gguf_clip_loader()` dropped from **6.98s → 0.06–0.11s** (~60–100× faster).

### 2. Row-Indexed, CPU-Resident `Embedding` Dequantization (`loader.py`, `ops.py`, `nodes.py`)
- **Cause:**
  1. `gguf_clip_loader()` eagerly ran `dequantize_tensor(token_embd.weight, dtype=torch.float16)` on CPU at load time to avoid runtime OOMs — adding **~0.8s CPU stall** and bloating Q4 `token_embd.weight` from `319 MB` to `778 MB` (and up to `~2.1 GB` on UMT5-XXL).
  2. Under `full_load=True`, `ModelPatcher.load()` copied the entire 319–778 MB embedding table to VRAM even though `Embedding` only looks up ~20–100 token rows (~60–100 KB) per prompt.
  3. Keeping `token_embd.weight` quantized originally marked it as `is_largest_weight`, overestimating peak dequant temp VRAM by 778 MB+.
- **Fix:**
  - Removed eager CPU `dequantize_tensor()` on `token_embd.weight` in `gguf_clip_loader()`.
  - Updated `GGMLOps.Embedding.forward_ggml_cast_weights()` to slice **only the requested token rows** (`self.weight.data[input]`), transfer just those ~100 KB to GPU, and dequantize only those rows (`max_abs_diff = 0.0`). Falls back to the full path if LoRA `patches` or `max_norm` are present.
  - Added `keep_on_cpu()` + `_apply()` override on `GGMLOps.Embedding` and filtered unpatched large `Embedding` modules (`vocab >= 64k`) in `GGUFModelPatcher._load_list()` so `token_embd.weight` stays on CPU with **0 MB VRAM**.
  - Excluded `token_embd.weight` and `output.weight` (`lm_head.weight`) from `is_largest_weight` VRAM temp-buffer estimation, and kept `lm_head` out of `GGUFModelPatcher._load_list()` (never used during Text Encoding). On large-vocab models like Qwen 3.5 9B (`248k × 4096`), leaving `lm_head` in `_load_list()` / `is_largest_weight` caused a **7,195 MB** offload buffer reservation that forced `0.00 MB loaded` on GPU in `lowvram` mode.
- **Result:** **0 MB VRAM** for `token_embd.weight` (**−319 MB** on Qwen3 Q4, **−778 MB** on Qwen3 Q8, **−1–2 GB** on UMT5/Gemma), **0.53–1.20 ms** per 77-token lookup, **bit-identical output (`max_abs_diff = 0.0`)**.

### 3. `dequant.py` & `ops.py` Hot-Path Cleanup
- **Cause:**
  - `dequantize_blocks_BF16()` converted BF16 via `(blocks.view(int16).to(int32) << 16).view(float32)` instead of using native `torch.bfloat16`.
  - Every K-quant / legacy-quant dequant call allocated small constant shift tensors (`[0, 4]`, `[0, 2, 4, 6]`, `range(8)`, `range(32)`, `KVALUES`) from CPU→GPU on every layer forward (~400+ tiny H2D allocations per pass).
  - `GGMLLayer.cast_bias_weight()` called `s.weight.to(device)` synchronously without `non_blocking` and even when already on the target device (constructing new `GGMLTensor` wrappers every layer).
- **Fix:**
  - Replaced `dequantize_blocks_BF16()` with a zero-copy `blocks.view(torch.bfloat16)`.
  - Added per-device `_CONST_CACHE` in `dequant.py` for tiny shift tensors and `KVALUES`.
  - Guarded `.to(device, non_blocking=non_blocking)` in `GGMLLayer.cast_bias_weight()` to skip no-op transfers.

### 4. CPU-Only `mmap` Detach in `lowvram` (`nodes.py`)
- **Cause:** When a GGUF model exceeded VRAM (`lowvram_model_memory > 0`), `GGUFModelPatcher.pin_weight_to_device()` and `load()` detached `np.memmap` by bouncing every offloaded CPU module `m.to(load_device).to(offload_device)` through GPU VRAM — wasting seconds and risking VRAM OOM on large encoders.
- **Fix:** Added `_detach_mmap_module(m)` to clone `torch.Tensor(p.data).clone()` directly on CPU while preserving `GGMLTensor` metadata (`tensor_type`, `tensor_shape`, `patches`, `is_largest_weight`). Zero GPU bounce, zero OOM risk.

### 5. Working Pinned Memory DMA for Offloaded `lowvram` Layers (`nodes.py`)
- **Cause:** `comfy.model_management.pin_memory()` checks `type(tensor).__name__ in PINNING_ALLOWED_TYPES`, which rejected `GGMLTensor` and returned `False`. As a result, offloaded `lowvram` GGUF layers were **never actually pinned** (~10.8 GB/s pageable H2D instead of ~25 GB/s pinned DMA).
- **Fix:** Updated `GGUFModelPatcher.pin_weight_to_device()` and `unpin_weight()` to pass a zero-copy `torch.Tensor(weight.data)` view (same `data_ptr()`) to `comfy.model_management.pin_memory()` / `unpin_memory()`.
- **Result:** Offloaded `lowvram` GGUF layers now pin cleanly (`is_pinned() == True`, ~2.3× faster H2D), obey ComfyUI's `MAX_PINNED_MEMORY` budget, and unpin cleanly on unload.

### 6. Additional Text Encoder Architectures & Vision `mmproj` Support (`loader.py`, `nodes.py`)
- Added `gemma2` (with `GEMMA3_SD_MAP`, `-1.0` RMSNorm correction, and SentencePiece tokenizer), `qwen2`, `mistral3` (with Tekken tokenizer support for 131072-vocab models), and **`qwen35`** (for **MOSS-Image** / **PAN 2** / Qwen 3.5 0.8B–27B) to `TXT_ARCH_LIST`.
- For `qwen35`, added `QWEN35_SD_MAP` (using the `model.language_model.` prefix expected by ComfyUI's `detect_te_model()`, mapping hybrid Gated DeltaNet `attn_qkv`/`attn_gate`/`ssm_*` + full-attention `attn_q/k/v/output`) and `qwen35_corrections()` reversing all `llama.cpp` conversions: `+1.0` RMSNorm offset (excluding `linear_attn.norm` which uses `add=False`), `ssm_a = -exp(A_log) -> A_log = log(-ssm_a)`, 2D→3D `conv1d.weight` unsqueeze, and `_unreorder_v_heads` (tiled→grouped inverse of `llama.cpp`'s `_LinearAttentionVReorderBase._reorder_v_heads` across all 8 DeltaNet tensors, done losslessly in-place on quantized blocks when `head_v_dim % block_size == 0`). Also fixed `get_gguf_metadata()` to handle `UINT32` + `.item()` under NumPy 2.x.
- Added **`qwen3vl` & `qwen35` `mmproj` vision loader** (`QWEN3VL_VISION_SD_MAP`, `_remap_deepstack_keys()`, and `model.visual.` vs `visual.` prefix handling for `detect_te_model()` across 2B/4B/8B/32B MiniMax H3) verified against `llama.cpp/conversion/qwen3vl.py` (`Qwen3VLVisionModel`), using `FastGGUFReader` automatically.
- Added optional **`mmproj` selector** (`auto` / `none` / explicit `.gguf` list, default `auto`) to `CLIPLoaderGGUF` in `nodes.py`.
- Added two standalone helper scripts in `tools/` for custom-connector TEs (e.g. Pruna `p-h3-image` Qwen3-VL-4B + `text_connector.*`):
  - `tools/inject_connector_gguf.py`: Surgically copies an existing quantized `.gguf` verbatim and appends `text_connector.*` tensors from `.safetensors` (no re-quantization, zero ComfyUI dependency).
  - `tools/convert_ph3_gguf.py`: End-to-end `llama.cpp` `convert_hf_to_gguf.py` + optional `llama-quantize` + automatic `text_connector.*` re-injection (works with stock `llama.cpp`, no patching required).

### 7. Native Dynamic VRAM (`ModelPatcherDynamic` / `comfy_aimdo`), `fast_disk=True`, Direct-Target-Dtype Triton Dequant, & `te_dtype` (`core/ops.py`, `core/loader.py`, `kernels/triton_dequant.py`, `nodes.py`)
- Registered `GGMLLayout(QuantizedLayout)` with `comfy.quant_ops.register_layout_class("GGMLLayout", GGMLLayout)` and `convert_sd_for_dynamic_vram()`, keeping unquantized `F32`/`F16`/`BF16` tensors as plain `torch.Tensor` and attaching `TensorFileSlice` (`tensor.data_offset` is already absolute) for `fast_disk=True` direct NVMe streaming into `aimdo` `HostBuffer`/VRAM. Fixed latent double-transpose in `GGMLLayout.dequantize()` (`QuantizedTensor.dequantize()` already applies deferred `.t()`).
- Added optional fused `@triton.jit` **direct-target-dtype** dequant kernels for all 7 Triton qtypes (`Q8_0`, `Q4_K`, `Q6_K`, `Q5_K`, `Q3_K`, `Q2_K`, `IQ4_XS` — single-pass directly to `fp32`/`bf16`/`fp16`, eliminating intermediate `fp16` buffer and second cast; `max_diff = 0.0` vs PyTorch) and per-model `dequant_backend` (`auto`/`triton`/`pytorch`).
- Added optional `te_dtype` (`default`/`bfloat16`/`float16`) to `CLIPLoaderGGUF`, covering both LLM (`transformer.forward` + `deepstack`) and `mmproj` vision encoder (`visual` + `fast_pos_embed_interpolate`), delivering **2.55× faster** warm 1,488-token MiniMax H3 VLM encoding (`8.90s → 3.49s`, `−44%` peak VRAM, `PSNR = 39.3 dB`).
- Added `tools/strip_gguf_layers.py` (lossless trailing-layer / `output.weight` trimmer), `tools/benchmark_te.py`, `tools/benchmark_gemv_bw.py`, and `docs/quantization_support.md`.
- **Result (RTX 3070 8 GB):** `Qwen3-4B-UD-Q4_K_XL.gguf` warm TE `0.196s` (faster than native CUDA INT8 `0.205s`); `Qwen3-VL-32B-pruned-Q4_K_M.gguf` warm TE `3.059s` (legacy) → `1.201s` (Dynamic + Triton + `fast_disk`, 2.55× faster).

### 8. Zero-Dependency NVRTC CUDA `__dp4a` `M = 1..8` GEMV, Fused `logits()`, Qwen 3.5 MTP, & CUDA Graphs (`kernels/cuda_gemv.py`, `core/ops.py`, `nodes.py`)
- Enabled `Text Generate` under Dynamic VRAM (`--disable-dynamic-vram` legacy mode keeps the explicit `_unsupported_gguf_generate` guard).
- Added self-contained NVRTC-compiled CUDA C++ vectorized `__dp4a` **`M = 1..8`** GEMV kernels (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`) using PyTorch's bundled `nvrtc64_*.dll` / `libnvrtc.so*` + system NVIDIA driver (`nvcuda.dll` / `libcuda.so.1`) via `ctypes` — zero `nvcc`, zero MSVC/gcc, ~110 ms compile, 100% CUDA Graph compatible, automatic fallback to Triton GEMV → PyTorch.
- Added **Qwen 3.5 GGUF MTP loading** (`core/loader.py`) and temporary GGUF MTP override to `"3"` (`M = 4`, optimal for single-pass `BM = 4` `__dp4a` kernels and lower draft `lm_head` overhead; `Qwen3.5-9B-UD-MTP-Q4_K_XL`: `61–80 tok/s`, `Qwen3.5-9B-MTP-Q8_0`: `15.2–20.1 tok/s`, **1.9×–2.4×** over `M = 1`).
- Enabled ComfyUI's built-in `FixedKV` + `prefetch_dynamic_vbars` + `graph_dynamic_vbar_blocks` on `Llama2_`-based GGUF TEs (`_enable_llama_cuda_graphs`), routed `BaseGenerate.logits()` through fused `M = 1` GEMV (`_patch_gguf_logits`, eliminating 1.5–3.1 GB FP32 dequant spikes per token), and added `_patch_missing_mmproj_guard()` so passing an image without `mmproj` raises a clear `RuntimeError` instead of encoding zeros.
- **Result (RTX 3070 8 GB):** `Qwen3-4B-UD-Q4_K_XL.gguf` `Text Generate` `2.7 tok/s` (PyTorch) → `35.1 tok/s` (Triton + CUDA Graphs) → **`97.2 tok/s` steady-state** (9.4× faster than native CUDA INT8 `10.3 tok/s`); `Qwen3-4B-UD-Q8_K_XL.gguf` **`63.8 tok/s`**; `Qwen3-VL-4B-Q4_K_M` **`93.1 it/s` peak**; `Qwen3.5-9B-UD-MTP-Q4_K_XL.gguf` **`61–80 tok/s`** (`mtp="3"`); `Qwen3.5-9B-MTP-Q8_0.gguf` **`15.2–20.1 tok/s`** (`mtp="3"`).

### 9. Opt-In `GGUF KV Cache` Node & Custom INT8 `KVCacheModel` (`kernels/int8_kv.py`, `core/kv_cache.py`, `nodes.py`)
- **Why (ComfyUI Core Patch Tracked Here):** ComfyUI's built-in `Int8FixedKVCache` (`comfy_kitchen.int8_decode`) currently hardcodes `head_dim == 256` and is only wired into `Qwen35_` (requiring `--use-ck-attention`); all other `Llama2_`-based LLMs (`Qwen3`, `Qwen3-VL`, `Qwen2.5`, `Llama 3`, `Mistral 3`, mostly `head_dim = 128`) allocate unquantized BF16 `FixedKV` directly in PyTorch VRAM without `KVCacheModel`.
- **Implementation (opt-in extra node, zero ComfyUI core edits):**
  - `nodes.py` (`GGUFKVCache`, display title `"GGUF KV Cache"`, `CLIP → CLIP`, `dtype: ["default", "int8"]`):
    - **Without this node** or with **`dtype = "default"`**: pure no-op (native ComfyUI KV cache unchanged; cleanly reverts if previously toggled to `"int8"` on the same CLIP).
    - With **`dtype = "int8"`**: enables custom INT8 `KVCacheModel` on `Llama2_`-based LLMs and native `Int8FixedKVCache` (`comfy_attention.method = "comfy_kitchen_int8"`) on `Qwen 3.5` without needing `--use-ck-attention`.
  - `kernels/int8_kv.py`: Pure PyTorch + Triton symmetric per-token per-head INT8 KV quantize/write kernels (prefill + CUDA-graphable decode) and fused INT8 online-softmax FlashDecoding supporting `head_dim in (64, 128, 256)` and GQA (`cos > 0.99995` vs BF16 `flash_attention_decode`, `1.27×–1.36×` faster at `seq = 129–2049`).
  - `core/kv_cache.py`: `GGUFInt8KVCache(FixedKV)` registered with ComfyUI's `KVCacheModel` (`state_tensors()` for `key`, `value`, `key_scale`, `value_scale`), plus idempotent `set_clip_kv_cache_dtype()` / `patch_llama_int8_kv_cache()` patching `Llama2_.init_kv_cache`, `LlamaAttention.forward` (only when `isinstance(past_key_value, GGUFInt8KVCache)`; Text Encoding `past_key_value=None` is untouched), and forwarding `SDClipModel.model_state` into `BaseGenerate.generate()`.
  - **Revisit / remove** if ComfyUI core extends `Int8FixedKVCache` + `KVCacheModel` to `Llama2_` / `head_dim = 128` in the future.
- **Result (`Qwen3-4B-UD-Q8_K_XL.gguf`, RTX 3070 8 GB, greedy `do_sample=False`):**
  - `KVCacheModel` Dynamic VRAM staged: **`24 MB`** (`max_len=256`), **`90 MB`** (`~650+256`), **`298 MB`** (`max_len=4096`, **−290 MB / −49%** vs ~588 MB BF16 KV); PyTorch peak alloc at `4096`: **`670.9 MiB → 82.6 MiB`**.
  - `graph breaks: 0, rogues: 0`; decode speed at `4096`: **`56.34 tok/s`** avg (`~60 it/s` steady) vs **`57.01 tok/s`** BF16 (**0.99×**); first **115–168 greedy tokens match bit-for-bit** before expected INT8 tie-break.

---

## Debugging Postmortems & Lessons Learned

### Bug 1: `BF16` Weights Staged at 2× Size (`FP32`) in VBAR + 1.7 GB Missing-Weight FP32 Zeros (`ops.py`)
- **Symptom:** `Qwen3-4B-UD-Q8_K_XL.gguf` (4.71 GB on disk) staged **`6,395 MB`** in `ModelPatcherDynamic` (vs `4,211 MB` for `qwen_3_4b_int8.safetensors`) and spilled out of 8 GB VRAM during `Text Generate` (`7.3 tok/s`). Similarly, `Qwen3.5-9B` without `mmproj` staged `1,738 MB` of empty `visual.*` weights.
- **How we found it:**
  1. Inspected GGUF tensor sizes by dtype: `Qwen3-4B-UD-Q8_K_XL.gguf` had `1,656 MB` of `BF16` weights (`token_embd` + 25 sensitive MLP layers) and `3,394 MB` of `Q8_0` = `5,051 MB` total, leaving ~1.58 GB unaccounted for.
  2. Printed per-module `m._v[2]` staged sizes after `clip.load_model()` and compared against `qwen_3_4b_int8.safetensors`: `embed_tokens` (`151936 × 2560`, `BF16`) was `1,483.8 MiB` (4 bytes/elem!) on GGUF vs `741.9 MiB` (2 bytes/elem) on safetensors, and every `BF16` MLP weight was `95.0 MiB` instead of `47.5 MiB`.
  3. Traced `comfy/model_patcher.py` (`vram_aligned_size` geometry calculation): `model_dtype = getattr(m, param_key + "_comfy_model_dtype", None) or weight.dtype`. Because `GGMLLayer.ggml_load_from_state_dict()` replaced `self.weight` without updating `self.weight_comfy_model_dtype`, it remained `torch.float32`, causing `ModelPatcherDynamic` to stage every non-quantized `BF16`/`FP16` tensor as `FP32`.
  4. Also inspected missing `visual.*` weights in `ggml_load_from_state_dict()`: `torch.zeros(self.in_features, self.out_features)` both allocated `float32` CPU RAM and had transposed `(in_features, out_features)` dimensions.
- **Fix:**
  - In `ggml_load_from_state_dict()`, set `self.weight_comfy_model_dtype = v.dtype` (and `bias_comfy_model_dtype = v.dtype`) when loading non-quantized tensors.
  - Allocate missing `Linear` weights as `(self.out_features, self.in_features)` in `torch.float16` on `device="meta"` under Dynamic VRAM (`0 MB` CPU RAM; ComfyUI's `materialize_meta_param` handles on-demand materialization if ever invoked).
- **Impact:** `Qwen3-4B-UD-Q8_K_XL.gguf` staged VRAM dropped `6,395 MB → 4,816 MB` (−1,579 MB) and `Text Generate` jumped `7.3 → 63.8 tok/s` (8.7× faster). `Qwen3.5-9B` without `mmproj` saved 1.7 GB CPU RAM and 861 MB VBAR staging.

### Bug 2: `GGMLOps.Embedding.host_rows()` Triggering 520 ms/tok CPU Full-Table Dequant (`ops.py`)
- **Symptom:** On `Qwen3.5-9B-Q8_0.gguf` (`9,952 MB` staged, spilling to RAM on 8 GB VRAM), `Text Generate` ran at **`1.05 s/it` (~1.3 tok/s)**, whereas `qwen3.5_9b_int8_convrot.safetensors` (`9,031 MB` staged, `mtp=False`) ran at **`9.2–10.5 it/s`** (~7–10× faster despite nearly identical size).
- **How we found it:**
  1. Verified VBAR residency, `miss_MB/tok`, `fast_disk`, `read_file_slice`, `steal_pin`, and `cudaHostRegister` side by side on both models — **all were nearly identical** (`miss_MB`: `2,811 MB/tok` vs `2,645 MB/tok`, `registered_pins`: `120` vs `103`, `steal_pin = 0`, `alloc_retries = 0`).
  2. Ran `torch.profiler` (CPU + CUDA) on `Qwen3.5-9B-Q8_0.gguf` decode: `Self CUDA time total` was only **`236 ms/tok`** (`Memcpy HtoD = 132 ms/tok`, `gemv_q8_0 = 17 ms/tok`), while `Self CPU time total` was **`713 ms/tok`**, with `aten::mul` spending **`1.588 s`** on CPU across 4 tokens.
  3. Hooked `dequantize_blocks_Q8_0` **specifically during pure decode tokens (steps 5–6, excluding prefill)** and logged `(blocks.device, blocks.shape, ms)`: immediately caught **`('cpu', (31784960, 34), 520.4 ms)`** once per token (`31,784,960 × 32 = 248,320 × 4,096` = the entire `embed_tokens` table!).
  4. Traced the caller: when `embed_tokens` is evicted from VRAM, ComfyUI calls `embed.host_rows(token_id)`. `MixedPrecisionOp.Embedding` overrides `host_rows()` for quantized tensors, but `GGMLOps.Embedding` (subclassing `manual_cast.Embedding`) did not — so `manual_cast.Embedding.host_rows()` ran `self.weight[idx]` on our `GGMLLayout` `QuantizedTensor`, falling through to `_dequant_and_fallback` and dequantizing all 248k rows (`1.08 GB → 2.03 GB`) on CPU every token.
- **Fix:** Overrode `GGMLOps.Embedding.host_rows()` (4 lines) to delegate to our row-indexed `forward_comfy_cast_weights()` whenever `_is_ggml_qt(self.weight)` is True (`~0.05 ms` instead of `520 ms`).
- **Impact:** `Qwen3.5-9B-Q8_0.gguf` jumped **`1.31 → 7.63 it/s` steady-state (5.8× faster)**, matching native `INT8` (`mtp=False`) at full PCIe 4.0 bandwidth.
- **Lesson for future profiling:** When a spilled Dynamic VRAM model is much slower than PCIe math predicts, always compare **`Self CUDA` vs `Self CPU`** in `torch.profiler` and hook dequant functions **only on steady-state decode steps (after prefill)** so prefill calls don't mask a single-call CPU dequant fallback.

---

## Verified Benchmarks (Qwen3-4B Text Encoder, RTX GPU)

| Metric | Before | After |
|---|---|---|
| `Qwen3-4B-UD-Q4_K_XL.gguf` `gguf_clip_loader` | `6.983 s` | **`0.112 s`** (~62× faster) |
| `Qwen3-4B-UD-Q8_K_XL.gguf` `gguf_clip_loader` | `~6.2 s` | **`0.060 s`** (~100× faster) |
| End-to-end ComfyUI run (`Q8_0` TE + Lumina2 + VAE) | `19.49 s` | **`12.63 s`** (faster than native INT8 TE at `14.74 s`) |
| `token_embd.weight` VRAM (`Q4_K` / `Q8_0`) | `778 MB` / `778 MB` | **`0 MB` on GPU** (CPU-resident; `0.53–1.20 ms` / 77 tokens) |
| Partial `lowvram` load (`Q8_0`, 2.1 GB usable VRAM) | GPU-bounce detach + unpinned H2D | **CPU detach + pinned DMA** (`1949 MB` loaded, `2173 MB` offloaded, `4122 MB` total vs `4864 MB` before) |
| Row-indexed `Embedding` numerical accuracy | — | **`max_abs_diff = 0.0`** |
| `Qwen3.5-9B-Q8_0.gguf` (`moss_image` TE, 427/427 LM keys) | Unsupported | **`0.075 s` load**, **`cos = 0.999558`** vs `qwen3.5_9b_int8_convrot.safetensors` |
| `p-h3-image-Qwen3VL-4B-Q4_K_M.gguf` + `mmproj-Qwen3VL-4B-Instruct-F16.gguf` (`minimax` TE) | Unsupported | **`0.083 s` load**, 0 missing keys (LLM + 315 visual + 6 connector), **`cos = 0.999985`** vs `p-h3-image_text_encoder_int8_convrot.safetensors` |

---

## Planned / Future Optimizations

1. **Optional `device` (`default` / `cpu`) input on GGUF CLIP loaders (`nodes.py`)**
   - Match core ComfyUI's `CLIPLoader` / `DualCLIPLoader` optional `device` widget so users can force a GGUF TE onto CPU and keep their diffusion model permanently resident in VRAM.
2. **Next-Gen TE Architectures (`core/loader.py`)**
   - Add `gemma4` (and verify `qwen35` mmproj vision encoder on a real file) once checked against `llama.cpp`'s `convert_hf_to_gguf.py`.
   - Consider a safe fallback warning for unknown standard `blk.*` LLM architectures that match `LLAMA_SD_MAP`.
3. **Mixed GGUF + Scaled FP8 in `DualCLIPLoaderGGUF` (`nodes.py`)**
   - Remove the `NotImplementedError` when pairing a GGUF encoder (e.g. `t5xxl` Q4_K) with a scaled FP8 encoder (e.g. `clip_l` FP8) by scoping `GGMLOps` per sub-model instead of globally.
4. **Legacy / Additional IQ Triton Dequant Kernels (`kernels/triton_dequant.py`)**
   - Add Triton kernels for legacy quants (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`) and remaining `IQ*` formats if needed.

---

## Checklist When Adding a New TE Architecture

Follow this sequence every time a new GGUF text encoder architecture (e.g. `gemma4`, future Qwen/Mistral/T5 variants) is added:

1. **Read `llama.cpp` converter source first:** Inspect `llama.cpp/conversion/*.py` (`modify_tensors`, mixins like `_LinearAttentionVReorderBase`, `_SHARED_INPUT_MERGES`) and `llama.cpp/src/models/<arch>.cpp` to list every non-trivial weight transformation:
   - Head permutations (`_reorder_v_heads`, RoPE Q/K permutes)
   - RMSNorm `+1.0` offsets (and verify which norms do **not** use `add=True`, e.g. `linear_attn.norm`)
   - Parameter reparameterizations (e.g. `ssm_a = -exp(A_log)` -> `A_log = log(-ssm_a)`)
   - Shape changes (e.g. 2D `conv1d` -> 3D `(C, 1, K)`)
   - Merged or split projections (`attn_qkv_gate`, `ssm_beta_alpha`, etc.)
2. **Check ComfyUI's `detect_te_model()` (`comfy/sd.py`):** Confirm the exact key prefix (`model.language_model.` vs `model.`) and key shapes ComfyUI uses to detect the model size and route to the right `CLIPType` / tokenizer.
3. **Check key-map ordering (`loader.py`):** Put longer/more-specific substrings before shorter ones in `*_SD_MAP` (e.g. `attn_qkv` before `attn_q`, `ssm_alpha` before `ssm_a`) so `sd_map_replace()` never causes partial substring collisions.
4. **Verify `0` missing/unexpected LM keys:** Load through `CLIPLoaderGGUF.load_patcher()` and assert zero missing language-model keys (missing `visual.*` keys are expected for text-only GGUFs without mmproj).
5. **Verify `lowvram` VRAM budgeting & pinning:** Test `patcher.load(lowvram_model_memory=2GB, full_load=False)` and check the log:
   - `buffer reserved` should be ~150–300 MB (not multi-GB from `token_embd` or `lm_head` being marked `is_largest_weight` or left in `_load_list()`).
   - `loaded` should fill most of usable VRAM (never `0.00 MB loaded`).
   - Offloaded `GGMLTensor` layers should detach on CPU and pin cleanly (`is_pinned() == True`).
6. **Verify numerical accuracy against a reference safetensors checkpoint:**
   - Compare individual non-rotated tensors (norms, `A_log`, `dt_bias`, `conv1d`, biases): expect `max_diff = 0.0`, `cos = 1.0`.
   - Compare final end-to-end `encode_from_tokens_scheduled()` conditioning on the same prompt: expect **`cos > 0.999`** (do not rely on `finite=True` alone).

---

## Engineering Guardrails for Future Changes

- **Zero ComfyUI core edits & zero new dependencies:** All changes must stay inside `ComfyUI-GGUF` and use only PyTorch, `gguf`, `numpy`, and existing ComfyUI APIs.
- **TTS GGUF Integration & CUDA-Graphed Batch Decode (`core/ops.py` + `kernels/cuda_gemv.py`):**
  - `core/loader.py` defines `TTS_ARCH_LIST = {"qwen3_tts", "vibevoice"}` (included in `TXT_ARCH_LIST`), preserving TTS keys with zero-copy `comfy_aimdo` file slices (and skipping `.embed_tokens.weight` / `.text_embedding.weight` from `is_largest_weight` VRAM estimation). `CLIPLoaderGGUF` delegates recognized TTS architectures to `ComfyUI-TTS`'s `load_tts_clip_from_sd()` hook (raising a clear error if `ComfyUI-TTS` is absent), marks `clip.cond_stage_model._is_tts_model = True` and `m._gguf_batched_decode = True` on `GGMLOps.Linear`, aligns `GGMLLayout` `orig_dtype` to `bfloat16` on BF16 GPUs, and `GGMLOps.Conv1d` handles 3D BF16/quantized Conv1d layers (e.g. Qwen3-TTS `speaker_encoder.*`, VibeVoice `semantic_tokenizer.*`) under `--disable-dynamic-vram`. `core/kv_cache.py` checks `_is_tts_model` to guard `GGUFKVCache(int8)` against TTS CLIPs.
  - **Centralized fused GEMV dispatch (`_in_cuda_graph_decode` + `_max_fused_gemv_m`):** Shared by both `GGMLOps.Linear.forward_comfy_cast_weights()` and the ATen `_try_ggml_linear()` fallback. `_in_cuda_graph_decode(tensor)` checks `graph._comfy_active` on `comfy.model_prefetch.MALLOC_GRAPHS` (never matching an inactive entry after `malloc_graph_end()`) plus device-scoped `torch.cuda.is_current_stream_capturing()`. Inside active CUDA graphs, `max_m = None` (unlimited chunked zero-dequant `__dp4a` GEMV, eliminating dense BF16 weight graph-pool pinning for any `M`, including `M > 32`). Outside CUDA graphs (eager calls), normal `CLIPTextEncode` stays strictly at `max_m = 8` for bit-for-bit conditioning parity, while TTS models (`_gguf_batched_decode = True`) opt into `_EAGER_MAX_M_BY_QTYPE` (`Q8_0: 32`, `Q4_K/Q5_K/IQ4_XS: 24`, `Q6_K: 16`; `BM=8` chunks for `Q8_0`, `BM=4` for K-quants/`IQ4_XS` — K-quant `BM=8` regressed `Q4_K` to `0.83–0.95×` on `sm_86`).
  - **Verified TTS GGUF Results (RTX 3070 8 GB, `0 breaks / 0 rogues`):**
    - `Qwen3-TTS-12Hz-1.7B-Base`: `Q4_K_M` runs at **`30.7–32.7 tok/s` (`2.45–2.62× RT`)** single-turn and **20 turns (~90s audio, `bs=20`, default `max_tokens=2048`) in `4.83s` (`236.8 tok/s`, `18.9× RT`, `1,118 MiB` peak torch)**.
    - `VibeVoice-7B`: `Q4_K_M` (`4,943 MB` CLIP staged, CPU-resident `embed_tokens`) + split `dit_w4a8_vae` companion (`432 MB` W4A8 DiT + BF16 VAE) runs at **`7.27 step/s` (`0.97× RT`, `bs=1`; `IQ4_XS`: `7.43 step/s` / `0.99× RT`)** vs native `asym_w4a8_int8` (`3.35 step/s` — **`2.17×` faster**) and `int8_convrot` (`1.94 step/s` — **`3.75×` faster**), and scales with `batch_size` to **`38.3` (`bs=8`) / `42.2` (`bs=12`; `32.47 step/s` / `4.33× RT` E2E, `13.67s` for 12t) / `42.5 eff step/s` (`bs=16`; `27.78 step/s` E2E)** on RTX 3070 8 GB (`0 breaks / 0 rogues`).
- **Check `llama.cpp` converter source first before implementing any new GGUF architecture:** Do not guess tensor conversions from key names or value ranges alone. Always inspect `llama.cpp`'s `conversion/*.py` (`modify_tensors`, mixins like `_LinearAttentionVReorderBase`, `_SHARED_INPUT_MERGES`) and `src/models/<arch>.cpp` first to catch non-obvious transformations such as head permutations (`_reorder_v_heads`, RoPE Q/K permute), RMSNorm `+1.0` offsets, `ssm_a = -exp(A_log)`, conv1d squeezes, or merged projections.
- **Verify against a reference safetensors checkpoint whenever available:** Compare both individual non-rotated tensors (`max_diff = 0.0`, `cos = 1.0`) and the final end-to-end encoded conditioning tensor (`cos > 0.999`) — never rely on `finite=True` alone.
- **Preserve backward compatibility:** Keep fallbacks for LoRA-patched weights (`weight.patches`), `max_norm` embeddings, and older ComfyUI builds where applicable.
- **Verify before pushing:** Always run `py_compile`, verify `max_abs_diff = 0.0` against reference dequantization, and test **both** `full_load=True` and `lowvram` (`full_load=False`) paths.
