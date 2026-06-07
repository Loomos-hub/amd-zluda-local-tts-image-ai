# 01 — Base setup (HIP + rocBLAS + ZLUDA + ComfyUI)

This is the one-time foundation. Get this right and both image gen and TTS work.

## 0. The card

Validated on an **AMD Radeon RX 6700 XT** — arch `gfx1031`, 12 GB VRAM, RDNA2. Find your arch
at <https://llvm.org/docs/AMDGPUUsage.html#processors> (RX 6800/6900 = `gfx1030`, RX 6600 =
`gfx1032`, RX 6700 XT = `gfx1031`). You'll need it for the rocBLAS step.

## 1. AMD driver

A recent AMD Adrenalin driver is fine (anything from early 2026 onward worked). No special build.

## 2. HIP SDK — version **6.2.4** (this matters)

Install **HIP SDK 6.2.4**. **Do NOT install 7.x** — it breaks ZLUDA (and has triggered a
trojan false-positive in some AV). Pin 6.2.4 and stay there.

Default install path used below: `C:\Program Files\AMD\ROCm\6.2\`.

## 3. rocBLAS tensile library for your GPU arch (critical)

The stock HIP SDK does **not** ship optimized GEMM kernels for consumer RDNA2 cards. Without the
arch-specific rocBLAS *tensile* library, every matmul fails with `CUBLAS_STATUS_NOT_SUPPORTED`.

- Get the community arch pack for your GPU (e.g. the **likelovewant** rocBLAS packs).
  For `gfx1031` the file was along the lines of
  `rocm.gfx1031.for.hip.sdk.6.2.4.*.7z`.
- Extract its contents into:
  `C:\Program Files\AMD\ROCm\6.2\bin\rocblas\library\`
- Match the pack to **your** arch (`gfx1030` / `gfx1032` / `gfx1031`) and to **HIP 6.2.4**.

## 4. Python 3.11

Use **Python 3.11** (3.11.9 here). If your everyday Python is a different version, point the
ComfyUI installer at 3.11 explicitly — newer Python can break the wheels.

## 5. ComfyUI + ZLUDA

The fastest path is the **[patientx/ComfyUI-Zluda](https://github.com/patientx/ComfyUI-Zluda)**
fork — it bundles the ZLUDA launcher, the cuDNN-wrapper node, and patch scripts. Follow its
install (`install.bat` / `install-n.bat`), which:

- creates a venv with a ZLUDA-patched **PyTorch 2.x +cu118** build,
- drops the ZLUDA binaries under `ComfyUI-Zluda\zluda\`,
- wires up the launcher (`comfyui-n.bat`).

ZLUDA used here: **3.9.5 nightly**. The compiled-kernel cache lives at
`%LOCALAPPDATA%\ZLUDA` — don't delete it, or you re-pay the one-time ~10-minute cold compile.

## 6. Windows gotchas that waste hours

- **Smart App Control (SAC):** SAC can block `nccl.dll` even with Defender exclusions in place.
  You may have to **turn SAC off** (Windows Security → App & browser control → Smart App Control).
  ⚠️ Turning SAC *on* again requires a Windows reset — it's a one-way switch. Decide deliberately.
- **Defender false positive:** Defender has flagged `nccl.dll` (e.g. `Trojan:Win32/Pomal!rfn`).
  Add a folder exclusion for your `ComfyUI-Zluda` directory and allow the specific detection if
  it recurs. (It's a known false positive with the ZLUDA stack.)

## 7. First launch

Launch via the fork's `comfyui-n.bat`. Notes:

- The **first image after a cold boot takes ~10–15 minutes** while ZLUDA compiles kernels for
  your card. This is one-time (cached). After that it's fast.
- The launcher's working flags for RDNA2 (set in `comfyui-n.bat`) include:
  `--use-quad-cross-attention --reserve-vram 0.9 --disable-async-offload --disable-pinned-memory`
  plus env `MIOPEN_FIND_MODE=2`. These avoid several ZLUDA-specific crashes.
- ⚠️ The launcher **git-pulls on every start**. Convenient, but an upstream change can alter
  behavior (see [05 — Troubleshooting](05-troubleshooting.md), the cuDNN regression). If you want
  a frozen setup, launch ComfyUI directly through `zluda.exe` and skip the pull.

Next: **[02 — Image generation](02-image-generation.md)** or
**[03 — Voice cloning](03-voice-cloning-tts.md)**.
