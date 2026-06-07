# 04 — ★ Running *any* PyTorch app on ZLUDA (not just ComfyUI)

This is the most reusable thing in the repo. ComfyUI-Zluda works because the fork ships a
specially-prepared PyTorch. But what if you want to run **some other** PyTorch program on your
AMD card — a TTS model, an LLM, a custom script? Here's the recipe that makes it work.

## The core problem

The ZLUDA launcher (`zluda.exe`) only redirects the CUDA **driver** (`nvcuda`). A fresh
`pip install torch` (CUDA build) also ships **real NVIDIA math libraries** (cuBLAS, cuSPARSE,
cuFFT, nvRTC). Those are *not* driver calls — they're compiled NVIDIA code that fails on ZLUDA
with errors like `CUBLAS_STATUS_NOT_SUPPORTED`. You have to replace those DLLs with ZLUDA's, and
disable a few torch features ZLUDA doesn't implement.

## The recipe

### 1. Install the CUDA build of torch (NOT the CPU build)

Use the **cu118** build (matches the ZLUDA stack here):

```
pip install torch==2.7.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu118
```

### 2. Swap NVIDIA math DLLs for ZLUDA's

Copy ZLUDA's DLLs into your venv's `torch/lib/`, renaming to the names torch expects. This is
exactly what the patientx fork's `patchzluda-n.bat` does — you're doing it for *your* venv. Back
up the originals first.

| ZLUDA DLL | Rename to (in `venv/Lib/site-packages/torch/lib/`) |
|---|---|
| `cublas.dll` | `cublas64_11.dll` |
| `cusparse.dll` | `cusparse64_11.dll` |
| `nvrtc.dll` | `nvrtc64_112_0.dll` |
| `cufft.dll` | `cufft64_10.dll` |
| `cufftw.dll` | `cufftw64_10.dll` |

> Do **not** replace `cublasLt` or `cudnn` — leave torch's. (cuDNN is instead disabled at runtime;
> see step 3.) The ZLUDA DLLs come from your `ComfyUI-Zluda\zluda\` folder.

### 3. Apply the runtime patch BEFORE importing torch.cuda

`import` the patch module **before** any torch CUDA use. It:
- sets `DISABLE_ADDMM_CUDA_LT=1` (cublasLt fallback),
- turns **TF32 off** (ZLUDA cuBLAS has no tensor-op math mode),
- routes **`topk` through the CPU** (unsupported on ZLUDA),
- forces **math attention** (disables flash / mem-efficient SDP),
- **disables cuDNN** (`torch.backends.cudnn.enabled = False`) — required, or convs like
  `conv_transpose1d` die with *"unable to find an engine."*

The ready-made module is [`scripts/zluda_patch.py`](../scripts/zluda_patch.py). Usage:

```python
import zluda_patch      # MUST be imported before you touch torch.cuda
import torch
print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
```

### 4. Launch through zluda.exe

Run your script via the ZLUDA launcher so the driver redirect is active:

```
C:\path\to\ComfyUI-Zluda\zluda\zluda.exe -- C:\path\to\venv\Scripts\python.exe your_script.py
```

Helpful env vars: `MIOPEN_FIND_MODE=2`, `MIOPEN_LOG_LEVEL=3`, `ZLUDA_COMGR_LOG_LEVEL=1`.

> Don't strip ROCm from your PATH — ZLUDA's cuBLAS dispatches to **rocBLAS**, whose DLL and
> arch tensile kernels live under the ROCm `bin` dir. Hiding it brings back
> `CUBLAS_STATUS_NOT_SUPPORTED`.

## That's it

With those four steps, an ordinary PyTorch program runs on your AMD card. The
[voice-cloning guide](03-voice-cloning-tts.md) is a concrete, working example of exactly this.

**Expect:** first run pays a one-time ZLUDA kernel compile; transformer / autoregressive models
run noticeably slower than on equivalent native CUDA, but they *run*.
