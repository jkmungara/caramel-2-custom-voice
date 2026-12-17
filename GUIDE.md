# Guide

How to set up and use everything in Caramel-2 + Custom Voice, and how it was built.
For the measurements behind it, see [docs/FINDINGS.md](docs/FINDINGS.md).

Contents

- [1. Setup](#1-setup)
- [2. Make it talk](#2-make-it-talk)
- [3. Voices and tones](#3-voices-and-tones)
- [4. Paragraphs](#4-paragraphs)
- [5. Custom voices](#5-custom-voices)
- [6. Manage voices](#6-manage-voices)
- [7. Benchmarks and quality checks](#7-benchmarks-and-quality-checks)
- [8. How we built this](#8-how-we-built-this)
- [9. Project layout](#9-project-layout)
- [10. Troubleshooting](#10-troubleshooting)

All commands run from the project folder.

## 1. Setup

Needs a Mac with Apple Silicon, about 5 GB of disk, and `uv` and `ffmpeg`
(`brew install uv ffmpeg`).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Download the unchanged original model from [naklecha/caramel-2 on Hugging Face](https://huggingface.co/naklecha/caramel-2)
(about 2.4 GB):

```bash
.venv/bin/hf download naklecha/caramel-2 config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors --local-dir weights
```

Run this once after cloning, before generating audio or building a voice. It downloads
the model, vocoder, built-in voices, configuration and tokenizer into `weights/` without
replacing custom `voice-<name>.safetensors` files. Generation works offline afterward.
The application reads these local files; it does not download them automatically.

The original assets and download cache are git-ignored and are not pushed to GitHub.
Custom voices (`weights/voice-*.safetensors`) are allowed in Git, so they can be shared
with this fork without uploading another copy of the original model.

Only for making custom voices (needs PyTorch, which Caramel-2 itself does not):

```bash
uv venv --python 3.12 tools/voice/.venv
uv pip install --python tools/voice/.venv/bin/python -r tools/voice/requirements.txt
curl -L -o tools/voice/audiovae.pth https://huggingface.co/openbmb/VoxCPM2/resolve/main/audiovae.pth
```

## 2. Make it talk

Command line (saves a WAV in `generations/`):

```bash
.venv/bin/python caramel.py "Hey, um... I'm Caramel. This is actually my voice."
.venv/bin/python caramel.py --voice siren --tone happy -o hello.wav "I can't believe you remembered."
afplay generations/hello.wav
```

| option | what it does |
| --- | --- |
| `--voice NAME` | any installed voice (built-in or custom) |
| `--tone` | `normal`, `thinking`, `happy`, `excited`, `serious`, `shout` |
| `--seed N` | a different take of the same line |
| `--best-of 1..4` | takes generated and scored, best kept (default 4; 1 is about twice as fast) |
| `--steps N` | flow steps (default 16; fewer is faster but rougher) |
| `--schedule` | guidance schedule; `cosine130_185` measured cleaner than the default |
| `-o NAME` | output file name inside `generations/`, or a full path |

In the text: `<p:200>`, `<p:500>`, `<p:900>` for pauses; write hesitations as spoken
("um,", "I... I think so"); write numbers as words.

Python (load the engine once, then reuse it):

```python
from pathlib import Path
from caramel import CaramelEngine

engine = CaramelEngine()
path, seconds, took = engine.generate(
    "Honestly, you can make me say anything.",
    voice="caramel-2-female",
    style="happy",                         # the tone
    output=Path("/full/path/happy.wav"),   # optional; a relative path keeps only the file name
)
print(path, seconds, took)

for chunk in engine.stream("Streaming starts playing in about 0.06 seconds.", voice="siren"):
    ...  # 48 kHz mono float32 numpy chunks
```

Web page (type text, pick a voice and tone, press Generate):

```bash
.venv/bin/python web.py      # then open http://127.0.0.1:7860
```

## 3. Voices and tones

Every tone for one voice, then play it:

```bash
.venv/bin/python -c "
from pathlib import Path
from caramel import CaramelEngine, STYLES, OUT_DIR
e = CaramelEngine()
for s in STYLES:
    e.generate('Honestly, you can make me say anything.', voice='siren', style=s, output=OUT_DIR / f'siren_{s}.wav')
"
for s in normal thinking happy excited serious shout; do echo $s; afplay generations/siren_$s.wav; done
```

## 4. Paragraphs

Long text causes more mistakes, so `tools/paragraph.py` splits a paragraph into sentences,
generates each one, and joins them with a 0.25 s gap:

```bash
.venv/bin/python tools/paragraph.py "So, um... last weekend I finally took that trip up to the lake. The water was so still it looked like glass." --voice siren -o lake.mp3
```

Several voices and tones at once (one file per combination):

```bash
.venv/bin/python tools/paragraph.py --file story.txt --voice caramel-2-female siren --style normal happy -o story.mp3
```

Options: `--seed`, `--schedule`, `--best-of`, `--gap`. Output is MP3 when the name ends in
`.mp3`.

## 5. Custom voices

Only make a voice from someone who has agreed. Use 5 to 10 seconds of one person speaking
clearly, with no music or other voices.

```bash
# 1. recording -> latents (normalizes loudness to -20 LUFS, trims silence at the ends)
tools/voice/.venv/bin/python tools/voice/encode_reference.py speaker.mp3 tools/voice/speaker.npy

# 2. latents -> weights/voice-speaker.safetensors (prints similarity to installed voices)
.venv/bin/python tools/voice/build_voice.py speaker tools/voice/speaker.npy

# 3. use it
.venv/bin/python caramel.py --voice speaker "Hi, this is my new voice."
```

| option | where | what it does |
| --- | --- | --- |
| `--max-seconds 10` | step 1 | use only the first 10 s |
| `--target-lufs -20` | step 1 | loudness to normalize to |
| `--force` | step 2 | replace an existing voice with the same name |

Reading the similarity numbers: below about 0.6 is clearly a different voice; 0.7-0.9 means
similar-sounding. Always listen: render a few lines and a few seeds.

If a voice sounds off, first listen to a round trip of the reference (encode, then decode
with Caramel-2's vocoder). If the round trip already sounds wrong, the recording is the
problem; otherwise try a longer or cleaner recording.

## 6. Manage voices

```bash
.venv/bin/python tools/voice/manage_voices.py list
.venv/bin/python tools/voice/manage_voices.py rename oldname newname
.venv/bin/python tools/voice/manage_voices.py remove name
```

Voice files are `weights/voice-<name>.safetensors`. Names use letters, digits, `-` and `_`.
Built-in voices cannot be renamed or removed. Custom `weights/voice-*.safetensors` files
can be committed to Git; original model assets remain ignored. Only share voices whose
source permissions allow redistribution.

## 7. Benchmarks and quality checks

Latency and output equivalence of this checkout (or another with `--src`):

```bash
.venv/bin/python tools/bench/latency.py base --save-ref base     # before a change
.venv/bin/python tools/bench/latency.py new --cmp-ref base       # after: speed + bitwise check
```

Interleaved A/B of two checkouts (the reliable way to compare speed on a Mac that throttles):

```bash
.venv/bin/python tools/bench/ab.py /path/to/old/checkout . --trials 3
```

Rough voice-quality proxies (clarity, vocal fry, breathiness) for any WAV/MP3 files:

```bash
.venv/bin/python tools/bench/voice_metrics.py generations/*.wav
```

Rules we followed: change one thing at a time; keep it only if output is bitwise equal (or
within a measured tolerance) and the speed gain shows up in interleaved A/B; otherwise revert.

## 8. How we built this

1. **Read the code and profile.** Each 160 ms patch costs ~42 ms, ~80% in 15 flow-decoder
   evaluations. Upstream output turned out bitwise reproducible, which allowed exact checks.
2. **Built the harness** (`tools/bench/`): median/p95, cold request, streaming first audio,
   memory, saved reference outputs, interleaved A/B in fresh processes.
3. **Tried each speed idea separately** and kept two: chunked vocoding during generation
   and a bitwise-equal Metal RoPE kernel. Warm-up, `mx.fast.rope`, `slice_update`, a
   whole-loop compile, batched or half-precision vocoding and quantization were measured and
   dropped (reasons in [docs/FINDINGS.md](docs/FINDINGS.md)).
4. **Compared upstream PRs #5 and #6** against our changes with the same harness.
5. **Investigated the rasp**: isolated mastering vs generation, then swept guidance
   schedules and step counts over many seeds; `cosine130_185` measured cleanest.
6. **Found the voice format**: matched module names and configs to VoxCPM2, confirmed the
   vocoder weights are identical to the VoxCPM2 VAE decoder, and confirmed the prefix layout
   `[103] patches [104]` exactly at position 0.
7. **Built the voice tool**: VoxCPM2 encoder (vendored, Apache-2.0) for latents,
   Caramel-2's own LMs for the prefix, loudness normalization for quiet recordings, and
   loading of `weights/voice-*.safetensors` in `caramel.py` and `web.py`.
8. **Tested end to end** from a fresh folder: rebuilt a voice from its recording
   (similarity 0.955 to the first build), generated with the CLI, Python and web page.

## 9. Project layout

```
caramel.py                  model, engine, CLI (loads custom voices)
web.py                      local web page
tools/paragraph.py          paragraphs, several voices/tones at once
tools/voice/                encode_reference.py, build_voice.py, manage_voices.py,
                            audio_vae_v2.py (VoxCPM2 encoder), requirements.txt
tools/bench/                latency.py, ab.py, voice_metrics.py
docs/FINDINGS.md            everything measured and learned
docs/performance.md         speed changes kept and rejected
CHANGELOG.md                what changed in this fork
weights/                    downloaded model assets (ignored), custom voice files (committable)
generations/                output audio (git-ignored)
```

## 10. Troubleshooting

| problem | fix |
| --- | --- |
| `afplay ... AudioFileOpen failed ('wht?')` | the file does not exist; check the path (relative `output=` paths save in `generations/`) |
| `KeyError: 'OLD'` in a shell one-liner | use `NAME=value cmd`, not `NAME=value && cmd`; or use `manage_voices.py` |
| a voice is missing from `--voice` | its file must be `weights/voice-<name>.safetensors` with tensors named `<name>.*` |
| voice sounds rough | try `--schedule cosine130_185`, a few `--seed` values, or a cleaner reference |
| mistakes on long text | generate sentence by sentence (`tools/paragraph.py`) |
| first command-line run slower than audio | normal one-time setup per process; reuse `CaramelEngine` or use `web.py` |
