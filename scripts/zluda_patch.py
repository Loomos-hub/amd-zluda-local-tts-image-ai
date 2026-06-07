"""
Minimal ZLUDA torch patches for running an arbitrary PyTorch app on an AMD GPU.

Import this module BEFORE you use torch.cuda:

    import zluda_patch   # noqa: F401
    import torch

It applies the runtime fixes ZLUDA needs on RDNA2 (validated on RX 6700 XT / gfx1031):
  - DISABLE_ADDMM_CUDA_LT=1   (cublasLt fallback)
  - TF32 off                  (ZLUDA cuBLAS has no tensor-op math mode)
  - topk -> CPU               (unsupported on ZLUDA)
  - math attention            (disable flash / mem-efficient SDP)
  - cuDNN DISABLED            (ZLUDA has no cuDNN engine for many convs, e.g. the
                               TTS vocoder's conv_transpose1d -> "unable to find an engine")

This is the standalone distillation of the patches in patientx/ComfyUI-Zluda's
comfy/customzluda/zluda.py, without that project's package-management side effects.
See docs/04-arbitrary-torch-on-zluda.md for the full recipe (DLL swap + launch).

MIT-licensed. No warranty.
"""
import os

# Must be set before torch import.
os.environ.setdefault("DISABLE_ADDMM_CUDA_LT", "1")  # cublasLt fix
# NOTE: do NOT strip ROCm from PATH — ZLUDA's cuBLAS dispatches to rocBLAS,
# whose DLL + arch tensile kernels live under the ROCm bin dir. Hiding it
# causes CUBLAS_STATUS_NOT_SUPPORTED (no GEMM kernels). A cu118 torch build
# uses the CUDA code path regardless, so ROCm-hiding is unnecessary here.

import torch  # noqa: E402

try:
    torch._dynamo.config.suppress_errors = True
except Exception:
    pass

# ZLUDA cuBLAS lacks tensor-op (TF32) math mode -> force standard math.
try:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
except Exception:
    pass

# topk is unsupported on ZLUDA -> run it on CPU and move back.
_topk = torch.topk
def _safe_topk(inp, *a, **k):
    dev = inp.device
    v, i = _topk(inp.cpu(), *a, **k)
    return torch.return_types.topk((v.to(dev), i.to(dev)))
torch.topk = _safe_topk

def _noop(*a, **k):
    pass

# Disable cuDNN: ZLUDA has no cuDNN engine for some convs (e.g. the codec
# vocoder's conv_transpose1d -> "unable to find an engine"). With cuDNN off,
# torch uses the native ATen/gemm conv path, which works under ZLUDA.
try:
    torch.backends.cudnn.enabled = False
except Exception:
    pass

# Attention backends: math fallback, disable mem-efficient / flash kernels.
try:
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp = _noop
except Exception:
    pass
try:
    torch.backends.cuda.enable_flash_sdp(False)
except Exception:
    pass
try:
    torch.backends.cuda.enable_math_sdp(True)
except Exception:
    pass

print("[zluda_patch] applied (DISABLE_ADDMM_CUDA_LT=1, tf32 off, safe_topk, cuDNN off, math-sdp)")
