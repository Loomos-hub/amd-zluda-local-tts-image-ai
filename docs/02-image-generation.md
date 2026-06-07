# 02 — Image generation (SDXL + Z-Image on ZLUDA)

Assumes you've done [01 — Base setup](01-base-setup.md) and have ComfyUI-Zluda launching.

## A. SDXL (Juggernaut) — the reliable workhorse

SDXL is U-Net based and runs well on ZLUDA/RDNA2. Drop a checkpoint into
`ComfyUI/models/checkpoints/` (e.g. a Juggernaut XL build) and use a normal txt2img graph.

**Validated speeds (RX 6700 XT, 12 GB):**

| Resolution | Path | Time/image |
|---|---|---|
| 512×512 | direct | ~15 s |
| 1216×832 (SDXL-native 16:9) | direct | ~50 s |
| 1024×1024 | direct (20 steps) | ~78 s |
| 1920×1080 | generate-native + 4× ESRGAN upscale + downscale | ~2:30 |

The **generate-at-native-bucket then upscale** path (e.g. UltraSharp / AnimeSharp) is both faster
*and* avoids the subject-duplication you get rendering 1080p directly in SDXL.

**Style transfer:** IP-Adapter (SDXL ViT-H) works — use `ip-adapter_sdxl_vit-h.safetensors`
with the matching `CLIP-ViT-H-14...` encoder (the bigG variant size-mismatches). One gotcha:
feeding a multi-pose *character sheet* as the style ref can produce a triptych — crop a single
head-and-shoulders portrait instead.

## B. Z-Image-Turbo — newer, photoreal, runs but slower

Z-Image (Tongyi Lab, Apache-2.0) has **native ComfyUI support** in recent builds. Install is
purely additive — drop 3 files in:

| File | Folder |
|---|---|
| `z_image_turbo_fp8_e4m3fn.safetensors` (fp8, ~5.7 GB — best for 12 GB) | `models/diffusion_models/` |
| `qwen_3_4b.safetensors` (text encoder, ~7.5 GB bf16) | `models/text_encoders/` |
| `ae.safetensors` (VAE, ~0.3 GB) | `models/vae/` |

(fp8 from a community repackage like `drbaph/Z-Image-Turbo-FP8`; encoder + VAE from
`Comfy-Org/z_image_turbo`. Use the bundled ComfyUI template "Z-Image-Turbo" for the node graph.)

**Key node settings** (the non-obvious ones):
- `CLIPLoader` type = **`lumina2`**
- `ModelSamplingAuraFlow` shift = **3**
- `KSampler`: **8 steps, CFG 1.0, sampler `res_multistep`, scheduler `simple`, denoise 1.0**
- Negative conditioning via `ConditioningZeroOut` of the positive (turbo uses CFG 1)
- Latent: `EmptySD3LatentImage`

**Benchmark (RX 6700 XT, 1024×1024, fp8):** cold 159 s, **warm ~144 s**. For comparison,
**SDXL at the same size was ~78 s** — so **Z-Image is ~2× slower** here (the DiT-on-RDNA2 tax).

**SDXL vs Z-Image — honest take:** Z-Image's strengths are photorealism, text rendering, and
prompt adherence. For **stylized / anime / illustration** output, a good SDXL checkpoint often
gives a punchier result *out of the box* and is faster. Z-Image shines with a matching LoRA or a
fine-tuned checkpoint (the anime Z-Image LoRA ecosystem is large). LoRA works (native ComfyUI
LoRA support includes Z-Image), but most community Z-Image LoRAs pair with the **bf16** base —
mixing with fp8 can need the bf16 model instead.

## C. ★ The cuDNN crash on RDNA2 — and the fix

**Symptom:** generation dies at **VAE decode** with
`RuntimeError: GET was unable to find an engine to execute this computation`,
or at the **sampler** with `cuDNN error: CUDNN_STATUS_EXECUTION_FAILED`. This can hit **both SDXL
and Z-Image** — it's a cuDNN/MIOpen problem, not a model problem. It appeared on recent ComfyUI
revisions that **enable cuDNN by default**, which RDNA2 can't satisfy for these convs.

**Why the GUI hides it:** the ComfyUI-Zluda `ovum-cudnn-wrapper` node auto-patches cuDNN via
frontend **JavaScript on page load**. So in the browser UI it "just works" — but if you drive
ComfyUI **headless via its HTTP API**, that JS never runs and you hit the crash.

**Fix — disable cuDNN globally for the server session.** Two ways:

1. **One HTTP call after the server is up** (best for API drivers):
   ```
   GET http://127.0.0.1:8188/ovum-cudnn-wrapper/cudnn/disable
   ```
   This sets `torch.backends.cudnn.enabled = False` for the process. See
   [`scripts/cudnn_fix.py`](../scripts/cudnn_fix.py) for a drop-in helper that waits for the
   server and calls this automatically (idempotent, and silently skips if the endpoint isn't
   present on a non-ZLUDA ComfyUI).

2. **In the GUI:** add the **CFZ CUDNN Toggle** node (from the ovum wrapper) set to
   `enable_cudnn = False`, or just let the GUI's auto-patch handle it.

> Avoid the per-node `cudnn_wrap_init` route when driving via the API — in at least one revision
> it raised `VAEDecode.decode() got an unexpected keyword argument 'extra_pnginfo'`. The global
> disable above is cleaner.

## D. Reproducible benchmark script

[`scripts/comfyui_zimage_benchmark.py`](../scripts/comfyui_zimage_benchmark.py) submits a
Z-Image and an SDXL workflow to a running server, applies the cuDNN fix, times each, and saves the
PNGs — a quick way to sanity-check your own card.
