# Quantization Support Matrix

Overview of which GGML quantization types are supported by each execution path in `ComfyUI-GGUF`:

| Quant Type | PyTorch Dequant (`kernels/dequant.py`) | Triton Dequant (`kernels/triton_dequant.py`, `M > 8` / TE / Diffusion) | Triton GEMV (`kernels/triton_dequant.py`, `M = 1` fallback) | CUDA `__dp4a` GEMV (`kernels/cuda_gemv.py`, `M = 1..8` Text Gen / MTP) |
|---|:---:|:---:|:---:|:---:|
| **`Q8_0`** | Yes | **Yes** | **Yes** | **Yes** (`M = 1..8`, single-pass) |
| **`Q6_K`** | Yes | **Yes** | **Yes** | **Yes** (`M = 1..4` 1-pass; `M = 5..8` 2-pass) |
| **`Q5_K`** | Yes | **Yes** | **Yes** | **Yes** (`M = 1..4` 1-pass; `M = 5..8` 2-pass) |
| **`Q4_K`** | Yes | **Yes** | **Yes** | **Yes** (`M = 1..4` 1-pass; `M = 5..8` 2-pass) |
| **`IQ4_XS`** | Yes | **Yes** | **Yes** | **Yes** (`M = 1..4` 1-pass; `M = 5..8` 2-pass) |
| **`Q3_K`** | Yes | **Yes** | No | No *(falls back to Triton/PyTorch dequant)* |
| **`Q2_K`** | Yes | **Yes** | No | No *(falls back to Triton/PyTorch dequant)* |
| **`Q5_1` / `Q5_0`** | Yes | No *(PyTorch)* | No | No *(falls back to PyTorch dequant)* |
| **`Q4_1` / `Q4_0`** | Yes | No *(PyTorch)* | No | No *(falls back to PyTorch dequant)* |
| **`IQ4_NL`** | Yes | No *(PyTorch)* | No | No *(falls back to PyTorch dequant)* |
| **`BF16`** | Yes *(bit-shift view)* | *(native PyTorch)* | *(native cuBLAS)* | *(native cuBLAS)* |
| **`F32` / `F16`** | *(pass-through)* | *(native PyTorch)* | *(native cuBLAS)* | *(native cuBLAS)* |
| **`IQ1_*` / `IQ2_*` / `IQ3_*`** | CPU `gguf` fallback | No | No | No |

## Dispatch Rules
- **Text Generation & MTP (`M = 1..8`, `dequant_backend = auto` / `triton`, CUDA `sm_61+`):**
  1. `kernels/cuda_gemv.py` (NVRTC-compiled CUDA C++ `__dp4a` GEMV, CUDA Graph compatible).
  2. Falls back to `kernels/triton_dequant.py` fused `M = 1` Triton GEMV if NVRTC is unavailable.
  3. Falls back to dequantize + cuBLAS for unsupported qtypes.
- **Text Encoding, Prefill & Diffusion (`M > 8`):**
  - Uses `kernels/triton_dequant.py` on CUDA when `dequant_backend = auto` or `triton` (otherwise `kernels/dequant.py` PyTorch dequant), followed by cuBLAS matmul.
  - All 7 Triton-supported qtypes (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q3_K`, `Q2_K`, `IQ4_XS`) dequantize **directly to the target compute dtype** (`fp32`, `bf16`, or `fp16`) in a single pass, avoiding an intermediate `fp16` buffer and second cast pass.
- **MTP on GGUF:**
  - Enabled native MTP modes (e.g. `"auto"`) are currently overridden to `"3"` (`M = 4`) in `nodes.py` so K-quant models stay on the single-pass `BM = 4` path. Setting `mtp = False` remains disabled.

## Text Encoding Precision (`te_dtype`)
`CLIPLoader (GGUF)` provides an optional `te_dtype` selector (`default`, `bfloat16`, `float16`) that controls the compute precision during text encoding (`clip.encode_from_tokens`):

- **`default`** *(recommended baseline)*: Leaves ComfyUI's native `fp32` text encoding completely untouched.
- **`bfloat16` / `float16`**: Runs both the text encoder LLM (including Qwen3-VL `deepstack` embeds) and `mmproj` vision encoder (`visual` / `vision_model`) in `bf16` / `fp16` instead of upcasting to `fp32`.
  - **Speed & VRAM (RTX 3070, Dynamic VRAM, warm 1,488-token `Qwen3-VL-32B-Q4_K_M` + `mmproj BF16`):** `8.91 s → 3.49 s` (**2.55× faster**), peak VRAM `1,043 MB → 579–653 MB` (**−37% to −44%**).
  - **Precision vs `default` (`fp32`):** Conditioning tensors are closely aligned (`cos_tok_mean = 0.993` on unnormalized 50-layer MiniMax H3 hidden states); same-seed A/B MiniMax H3 image output measured `MAE = 0.58/255`, `PSNR = 39.30 dB` (visually near-identical).
  - **Cold-load note:** If a large model (e.g. 15 GB 32B) is unloaded between runs and streamed from disk (`fast_disk=True`), disk/PCIe I/O can mask the compute speedup; `bfloat16` shines most when the text encoder stays warm in memory across prompts or when reducing peak VRAM.
  - **Text Generation (`clip.generate()`):** Already runs in `bf16` natively on CUDA regardless of `te_dtype`.
