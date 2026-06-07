"""
comfyui_zimage_benchmark.py — quick Z-Image vs SDXL speed/quality check on a running
ComfyUI-Zluda server (AMD RDNA2 / ZLUDA).

What it does (non-destructive — only POSTs workflows + saves PNGs into ./bench_out):
  1. Z-Image-Turbo cold  (1024x1024) — includes the one-time ZLUDA kernel compile
  2. Z-Image-Turbo warm  (1024x1024) — steady-state number
  3. SDXL checkpoint     (1024x1024, direct) — same prompt, for comparison

Applies the RDNA2 cuDNN fix first (see cudnn_fix.py / docs/02), so VAE decode doesn't crash.

Prereqs:
  - ComfyUI-Zluda running on http://127.0.0.1:8188
  - Z-Image files installed (diffusion_models/z_image_turbo_fp8_e4m3fn.safetensors,
    text_encoders/qwen_3_4b.safetensors, vae/ae.safetensors) — see docs/02
  - An SDXL checkpoint in models/checkpoints/ — set SDXL_CKPT below

Stdlib only. MIT-licensed. No warranty.
"""
import json, time, urllib.request, urllib.parse
from pathlib import Path
from datetime import datetime

HOST = "http://127.0.0.1:8188"
OUT = Path("./bench_out"); OUT.mkdir(exist_ok=True)

# --- edit these to match your install ---
ZIMAGE_UNET = "z_image_turbo_fp8_e4m3fn.safetensors"
ZIMAGE_CLIP = "qwen_3_4b.safetensors"
ZIMAGE_VAE  = "ae.safetensors"
SDXL_CKPT   = "your_sdxl_checkpoint.safetensors"   # <-- set this
# ----------------------------------------

PROMPT = ("cinematic portrait of a lone explorer on a windswept ridge at dusk, "
          "detailed gear, dramatic rim light, highly detailed, sharp focus")
NEG = "blurry, low quality, watermark, text, deformed, extra limbs"
SEED = 123456789


def log(m): print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)

def http(method, url, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    h = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(url, data=data, method=method, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        b = r.read().decode()
    return json.loads(b) if b else {}

def wait_server(timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        try:
            http("GET", f"{HOST}/system_stats", timeout=3); return
        except Exception:
            time.sleep(2)
    raise RuntimeError("server not up")

def run(name, wf, prefix, timeout=2400):
    log(f"--- {name}: submitting ---")
    t0 = time.time()
    pid = http("POST", f"{HOST}/prompt", {"prompt": wf, "client_id": "bench"}).get("prompt_id")
    if not pid:
        raise RuntimeError("workflow rejected")
    end = time.time() + timeout
    while time.time() < end:
        try:
            e = http("GET", f"{HOST}/history/{pid}", timeout=10).get(pid)
            if e:
                for _, no in (e.get("outputs") or {}).items():
                    if no.get("images"):
                        img = no["images"][0]
                        qs = urllib.parse.urlencode({"filename": img["filename"],
                            "subfolder": img.get("subfolder", ""), "type": img.get("type", "output")})
                        raw = urllib.request.urlopen(f"{HOST}/view?{qs}", timeout=60).read()
                        (OUT / f"{prefix}.png").write_bytes(raw)
                        el = time.time() - t0
                        log(f"--- {name}: DONE in {el:.1f}s -> {prefix}.png ---")
                        return el
                if (e.get("status") or {}).get("status_str") == "error":
                    raise RuntimeError("comfy error: " + json.dumps(e.get("status"))[:500])
        except urllib.error.HTTPError as ex:
            if ex.code != 404: raise
        time.sleep(3)
    raise RuntimeError(f"timeout after {timeout}s")

def zimage_wf(w, h, seed, prefix):
    return {
        "28": {"class_type":"UNETLoader","inputs":{"unet_name":ZIMAGE_UNET,"weight_dtype":"default"}},
        "30": {"class_type":"CLIPLoader","inputs":{"clip_name":ZIMAGE_CLIP,"type":"lumina2","device":"default"}},
        "29": {"class_type":"VAELoader","inputs":{"vae_name":ZIMAGE_VAE}},
        "27": {"class_type":"CLIPTextEncode","inputs":{"clip":["30",0],"text":PROMPT}},
        "33": {"class_type":"ConditioningZeroOut","inputs":{"conditioning":["27",0]}},
        "13": {"class_type":"EmptySD3LatentImage","inputs":{"width":w,"height":h,"batch_size":1}},
        "11": {"class_type":"ModelSamplingAuraFlow","inputs":{"model":["28",0],"shift":3.0}},
        "3":  {"class_type":"KSampler","inputs":{"model":["11",0],"positive":["27",0],"negative":["33",0],
               "latent_image":["13",0],"seed":seed,"steps":8,"cfg":1.0,
               "sampler_name":"res_multistep","scheduler":"simple","denoise":1.0}},
        "8":  {"class_type":"VAEDecode","inputs":{"samples":["3",0],"vae":["29",0]}},
        "9":  {"class_type":"SaveImage","inputs":{"filename_prefix":prefix,"images":["8",0]}},
    }

def sdxl_wf(w, h, seed, prefix):
    return {
        "4": {"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":SDXL_CKPT}},
        "6": {"class_type":"CLIPTextEncode","inputs":{"text":PROMPT,"clip":["4",1]}},
        "7": {"class_type":"CLIPTextEncode","inputs":{"text":NEG,"clip":["4",1]}},
        "5": {"class_type":"EmptyLatentImage","inputs":{"width":w,"height":h,"batch_size":1}},
        "3": {"class_type":"KSampler","inputs":{"seed":seed,"steps":20,"cfg":7.0,"sampler_name":"euler",
              "scheduler":"normal","denoise":1.0,"model":["4",0],"positive":["6",0],
              "negative":["7",0],"latent_image":["5",0]}},
        "8": {"class_type":"VAEDecode","inputs":{"samples":["3",0],"vae":["4",2]}},
        "9": {"class_type":"SaveImage","inputs":{"filename_prefix":prefix,"images":["8",0]}},
    }

log("waiting for server..."); wait_server(); log("server up.")
# RDNA2 cuDNN fix (see docs/02) — without this, VAE decode crashes via the API.
try:
    http("GET", f"{HOST}/ovum-cudnn-wrapper/cudnn/disable", timeout=10)
    log("cuDNN disabled.")
except Exception as e:
    log(f"cuDNN disable skipped: {e}")

results = {}
for name, wf, prefix, to in [
    ("Z-Image COLD", zimage_wf(1024,1024,SEED,"zimage_cold"), "zimage_cold", 2400),
    ("Z-Image WARM", zimage_wf(1024,1024,SEED+1,"zimage_warm"), "zimage_warm", 600),
    ("SDXL",         sdxl_wf(1024,1024,SEED,"sdxl"),           "sdxl",       1200),
]:
    try:
        results[name] = f"{run(name, wf, prefix, to):.1f}s"
    except Exception as e:
        results[name] = f"FAILED: {e}"
        log(f"!!! {name} FAILED: {e}")

log("=" * 40)
for k, v in results.items():
    log(f"  {k:14s}: {v}")
log("=" * 40)
