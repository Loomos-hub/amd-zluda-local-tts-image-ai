# 05 — Troubleshooting (every error we hit → the fix)

| Error / symptom | Cause | Fix |
|---|---|---|
| `CUBLAS_STATUS_NOT_SUPPORTED` on any matmul | rocBLAS has no GEMM kernels for your GPU arch, **or** ROCm was stripped from PATH | Install the **arch-specific rocBLAS tensile library** for your `gfxNNNN` into `...\ROCm\6.2\bin\rocblas\library\` (docs/01). Don't remove ROCm from PATH. |
| `GET was unable to find an engine to execute this computation` (at VAE decode, or a TTS vocoder conv) | ZLUDA has no **cuDNN** engine for these convs on RDNA2 | **Disable cuDNN.** ComfyUI API: `GET /ovum-cudnn-wrapper/cudnn/disable`. Standalone: `torch.backends.cudnn.enabled = False` before use (docs/02, docs/04). |
| `cuDNN error: CUDNN_STATUS_EXECUTION_FAILED` (at the sampler) | Same cuDNN-on-RDNA2 problem, hit earlier in the graph | Same fix — disable cuDNN globally. |
| Image gen works in the **browser UI** but **crashes via the API** | The GUI's JS auto-patches cuDNN on load; the API path never runs that JS | Call the cuDNN-disable endpoint yourself after the server is up — see [`scripts/cudnn_fix.py`](../scripts/cudnn_fix.py). |
| `VAEDecode.decode() got an unexpected keyword argument 'extra_pnginfo'` | The per-node `cudnn_wrap_init` route mis-wraps VAEDecode on the API path (some revisions) | Don't use per-node wrapping for API runs; use the **global** `cudnn/disable` instead. |
| `nccl.dll` missing / blocked; ComfyUI won't start | **Smart App Control** or **Defender** false-positive blocked it | Turn **SAC off** (one-way; needs reset to re-enable) and/or add a Defender folder exclusion + allow the detection (docs/01). |
| Everything is broken after a recent ComfyUI auto-update | The launcher **git-pulls on start**; an upstream change (e.g. enabling cuDNN by default) regressed RDNA2 | Apply the cuDNN-disable fix; or pin your ComfyUI commit and launch without the pull (docs/01 §7). |
| First image/audio "hangs" for ~10–15 min on *"Compilation is in progress"* | One-time **ZLUDA kernel compile** for your card | Wait it out once. It's cached at `%LOCALAPPDATA%\ZLUDA` — don't delete that folder. |
| Random crashes with async offload / pinned memory | ComfyUI defaults incompatible with older ZLUDA | Launch with `--disable-async-offload --disable-pinned-memory --use-quad-cross-attention` (docs/01). |
| `RuntimeError: ... topk ...` on a non-ComfyUI app | `topk` unsupported on ZLUDA | The `zluda_patch.py` reroutes `topk` to CPU — import it before torch (docs/04). |
| HIP SDK 7.x installed, ZLUDA now broken / AV alarms | 7.x is incompatible with this ZLUDA stack | Uninstall, install **HIP SDK 6.2.4**. |
| Z-Image loads but is very slow | DiT architecture on RDNA2/ZLUDA | Expected (~2× SDXL here). Use fp8 for 12 GB; consider SDXL for stylized work; native CUDA is the real fix. |
| `SoX could not be found` / `flash-attn is not installed` (TTS) | Optional deps | Harmless warnings — ignore (or install SoX). The patch forces math attention regardless. |

## General debugging order on RDNA2 + ZLUDA

1. Is the **rocBLAS arch library** in place? (matmul failures)
2. Is **cuDNN disabled**? (conv "no engine" failures — by far the most common)
3. Are you on **HIP 6.2.4** (not 7.x)?
4. For non-ComfyUI apps: did you **swap the ZLUDA DLLs** into torch and **import the patch first**?
5. Did you **launch through `zluda.exe`**?
