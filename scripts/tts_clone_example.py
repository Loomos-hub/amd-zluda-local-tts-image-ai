"""
tts_clone_example.py — Qwen3-TTS voice cloning on an AMD GPU via ZLUDA.

A minimal, working example of the arbitrary-torch-on-ZLUDA recipe (docs/04) applied to TTS.
Clones the voice in REF_WAV and reads TEXT in that voice.

VOICE RIGHTS: only use a voice you have the right to — your own voice, a consented voice, or a
permissive/CC0 clip. Do NOT clone protected/commercial voices (e.g. an ElevenLabs voice) or
anyone's voice without permission. To just test your setup, use a Qwen3-TTS built-in preset voice
instead of cloning (see docs/03). This repo ships no real or proprietary voice.

Launch through the ZLUDA driver (NOT plain python):

    set MIOPEN_FIND_MODE=2
    C:\path\to\ComfyUI-Zluda\zluda\zluda.exe -- C:\path\to\tts-venv\Scripts\python.exe tts_clone_example.py

Prereqs (see docs/03):
  - an isolated venv with the ZLUDA-patched torch (cu118 + DLL swap, per docs/04)
  - pip install qwen-tts soundfile
  - zluda_patch.py on the path (imported below, BEFORE torch)

Edit the three paths/strings marked below.

MIT-licensed. No warranty.
"""
import time
import zluda_patch  # noqa: F401 — applies ZLUDA torch patches; MUST precede torch use
import torch
import soundfile as sf

# --- edit these ---
# REF_WAV: a ~10-15s clip of a voice you have the RIGHT to use (your own / consented / CC0).
# Do NOT use protected or commercial voices. For a no-clone test, use a Qwen3 preset voice.
REF_WAV  = "reference_voice.wav"
REF_TEXT = "Exact transcript of the reference clip goes here."
TEXT     = "This sentence will be spoken in the cloned voice."
OUT      = "output.wav"
# ------------------
MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


log(f"torch {torch.__version__} cuda_build={torch.version.cuda}")
log(f"cuda.is_available() = {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA not available under ZLUDA — check the DLL swap + launch (docs/04).")
log(f"device = {torch.cuda.get_device_name(0)}")

ref_audio, sr_ref = sf.read(REF_WAV, dtype="float32")

from qwen_tts import Qwen3TTSModel  # noqa: E402
log(f"loading {MODEL} on cuda (fp16)...")
t0 = time.time()
try:
    model = Qwen3TTSModel.from_pretrained(MODEL, device_map="cuda", dtype=torch.float16)
except TypeError:  # older signature
    model = Qwen3TTSModel.from_pretrained(MODEL, device_map="cuda", torch_dtype=torch.float16)
log(f"model loaded in {time.time()-t0:.0f}s")

log("generating (first run includes the one-time ZLUDA kernel compile)...")
t0 = time.time()
wavs, sr = model.generate_voice_clone(
    text=TEXT, language="English",
    ref_audio=(ref_audio, sr_ref), ref_text=REF_TEXT,
)
el = time.time() - t0
dur = len(wavs[0]) / sr
sf.write(OUT, wavs[0], sr)
log(f"done: audio={dur:.1f}s gen={el:.0f}s RTF={el/dur:.2f}x -> {OUT}")
