# 03 — Voice synthesis & cloning (Qwen3-TTS) on AMD via ZLUDA

The part people say can't be done. It can. This is a direct application of
[04 — Arbitrary torch on ZLUDA](04-arbitrary-torch-on-zluda.md).

> ## ⚠️ Voice rights — read this first
> Voice cloning is powerful and easy to misuse. **Only clone voices you have the right to use:**
> your own voice, a voice you have explicit permission for, or a clip with a permissive/CC0 license.
> **Do NOT clone protected or commercial voices** — e.g. voices owned or licensed by a TTS provider
> (such as ElevenLabs voices), celebrity/actor voices, or anyone who hasn't consented. That can
> infringe copyright, licensing terms, and personality/likeness rights.
>
> **For testing, use Qwen3-TTS's own built-in / preset voices** — they ship with the model and need
> no reference clip, so you can verify your setup without touching anyone else's voice. See the
> [Qwen3-TTS docs](https://github.com/QwenLM) for the preset-speaker / text-to-speech API. The
> examples here use neutral placeholders only — no real or proprietary voice is included in this repo.

## Why it needs special handling

TTS models aren't ComfyUI — they're standalone PyTorch. So the ComfyUI-Zluda venv won't help you;
you build your **own** venv and apply the arbitrary-torch recipe. Two extra wrinkles on RDNA2:

- The codec **vocoder uses `conv_transpose1d`**, which has **no cuDNN engine** under ZLUDA →
  `GET was unable to find an engine`. Disabling cuDNN (the patch does this) fixes it.
- Qwen3-TTS dependencies can clash with a ComfyUI venv (different `transformers` versions) — so
  **keep it isolated** in its own venv.

## Setup

1. **Create an isolated venv** (Python 3.11):
   ```
   python -m venv C:\path\to\tts-venv
   C:\path\to\tts-venv\Scripts\activate
   ```
2. **Install the CUDA-build torch + swap ZLUDA DLLs + the runtime patch** — follow
   [04 — Arbitrary torch on ZLUDA](04-arbitrary-torch-on-zluda.md) exactly, in this venv.
3. **Install the TTS stack:**
   ```
   pip install qwen-tts soundfile faster-whisper
   ```
   (`faster-whisper` is only needed if you want to auto-transcribe your reference clip; you can
   also hardcode the reference transcript.)
4. **Model:** `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (downloads on first run).

## Cloning a voice

First, **confirm you have the rights to the voice** (see the box above) — your own voice, a
consented voice, or a permissive/CC0 clip. For just verifying your ZLUDA setup, prefer a **Qwen3
preset voice** (no reference clip needed) instead of cloning anything.

To clone a voice you own/are permitted to use: you need a **short clean reference clip** (~10–15 s)
and its transcript. Then it's a few lines — see
[`scripts/tts_clone_example.py`](../scripts/tts_clone_example.py). The essence:

```python
import zluda_patch            # BEFORE torch — applies the ZLUDA patches
import torch, soundfile as sf
from qwen_tts import Qwen3TTSModel

model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda", dtype=torch.float16)

ref_audio, sr = sf.read("reference_voice.wav", dtype="float32")
wavs, out_sr = model.generate_voice_clone(
    text="The text you want spoken in the cloned voice.",
    language="English",
    ref_audio=(ref_audio, sr),
    ref_text="Exact transcript of the reference clip.",
)
sf.write("output.wav", wavs[0], out_sr)
```

Launch it through `zluda.exe` (see script header).

## Results on an RX 6700 XT

- Voice clone quality from a ~12 s reference: **excellent** — clean, natural delivery.
- Steady-state **RTF ≈ 5.4×** on GPU (i.e. ~5.4 s of compute per 1 s of audio) vs ~8.4× on CPU.
  So GPU is the better path, but RDNA2 + ZLUDA is **not** fast — budget accordingly for long
  passages. (This is the autoregressive-decode-on-ZLUDA tax; native CUDA is far faster.)
- **Emotion:** clone mode carries emotion from the **reference clip**. Want an angry read? Clone
  from an angry reference. Build a small library of reference clips per emotion and pick per line.

## Gotchas

- A harmless `SoX could not be found` warning may print — ignore it (or install SoX) unless you
  need its resampling.
- `flash-attn is not installed` warning — also harmless; the patch forces math attention anyway.
- First generation includes the one-time ZLUDA kernel compile (the log will sit on
  *"Compilation is in progress. Please wait..."* for a while). Subsequent runs are steady-state.
