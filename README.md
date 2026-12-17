# Caramel-2 + Custom Voice

A fork of [Caramel-2](https://github.com/naklecha/caramel-2) by [Cloudy](https://cloudy.so) that adds **custom voices** made from a short recording, and makes generation **faster**. Everything below the fork notes is the original README, still accurate for this fork.

## hear the voices

Five voice previews: the original `caramel-2-female` and four custom voices made with this fork.

**[▶ Listen to all five voices](https://jkmungara.github.io/caramel-2-custom-voice/)** — opens a page with audio players.

The WAV files below are also available to download. The names also work with `--voice`.

### Included with the original model

Start with the original voice as a baseline.

| Voice | Source | Sample |
| --- | --- | --- |
| Caramel-2-female (`caramel-2-female`) | Included with Caramel-2 | [caramel-2-female.wav](samples/caramel-2-female.wav) |

### Hear what our custom voices add

Four voices created with this fork, using the same base model. Listen and pick your favorite.

| Voice | Source | Sample |
| --- | --- | --- |
| `Hope` | Added by this fork | [Hope.wav](samples/Hope.wav) |
| `Jessica` | Added by this fork | [Jessica.wav](samples/Jessica.wav) |
| `Siren` | Added by this fork | [Siren.wav](samples/Siren.wav) |
| `Sky` | Added by this fork | [Sky.wav](samples/Sky.wav) |

To generate your own text after [setup](GUIDE.md#1-setup):

```bash
.venv/bin/python caramel.py --voice Sky "Hey, how is your day going?"
```

## what this fork adds

- **Custom voices.** Turn a clean 5 to 10 second recording into a new voice with two commands, then use it with `--voice <name>`, from Python, or on the web page. See [custom voices](#custom-voices).
- **Faster generation, same output.** 7 to 10% faster with `--best-of 1` and 14 to 18% faster with the default four takes, measured on an M5 Pro. Seeded output of the acoustic model is unchanged. Details in [docs/performance.md](docs/performance.md).
- **Lower peak memory**, about 5.4 GB down to about 3 GB for the clips we tested.

The full list is in [CHANGELOG.md](CHANGELOG.md). How to use everything is in [GUIDE.md](GUIDE.md), and everything we measured and learned is in [docs/FINDINGS.md](docs/FINDINGS.md).

## custom voices

Only make a voice from someone who has agreed to it. Voice files are personal data. Custom `weights/voice-*.safetensors` files can be committed to this repository when source permissions allow redistribution. Original model assets are git-ignored; download them from Hugging Face as described in [setup](GUIDE.md#1-setup).

A Caramel-2 voice is a short reference recording, already run through the model and saved as `weights/voice-<name>.safetensors`. Caramel-2's vocoder is the decoder of the VoxCPM2 audio VAE (identical weights), so the VoxCPM2 encoder turns a recording into latents Caramel-2 understands.

One-time setup for the voice tool, which needs PyTorch (Caramel-2 itself does not):

```bash
uv venv --python 3.12 tools/voice/.venv
uv pip install --python tools/voice/.venv/bin/python -r tools/voice/requirements.txt
curl -L -o tools/voice/audiovae.pth https://huggingface.co/openbmb/VoxCPM2/resolve/main/audiovae.pth
```

Make a voice:

```bash
# 1. recording -> latents (loudness is normalized to -20 LUFS, silence at the ends trimmed)
tools/voice/.venv/bin/python tools/voice/encode_reference.py speaker.mp3 speaker.npy

# 2. latents -> weights/voice-speaker.safetensors
.venv/bin/python tools/voice/build_voice.py speaker speaker.npy

# 3. use it
.venv/bin/python caramel.py --voice speaker "Hi, this is my new voice."
```

Tips:

- 5 to 10 seconds of one person speaking, no music or other voices. Longer works but each line costs a little more.
- Quiet recordings are fine, the tool raises them to -20 LUFS. Use `--max-seconds 10` to cut a long one.
- `build_voice.py` prints how similar the new voice is to the installed ones. Below about 0.6 means clearly different.
- Listen to a few lines. If it sounds off, try a cleaner or longer recording.

---

# Caramel-2, a voice model that runs on your MacBook

![Caramel-2](cover.png)

**Caramel-2 is a 1.1B parameter text-to-speech model that we believe is the current state-of-the-art at producing human-sounding audio.** It's free, open source and runs on consumer-grade hardware.

You type a sentence and it says it like a person would. It can laugh, hesitate and stutter the way humans do. There are two English voices, one female and one male, and everything runs offline on a Mac with Apple Silicon.

It was built entirely on [Cloudy](https://cloudy.so).

- [Listen to it](https://cloudy.so/caramel), the post has 16 clips
- [Download the model](https://huggingface.co/naklecha/caramel-2) from Hugging Face
- It's free to use, including commercially

## set it up

The easy way is to let your coding agent do it. Copy this prompt into Claude Code, Codex or Cursor. It asks what you want to make first, then sets everything up. If you don't have a Mac, it can try to get Caramel-2 running on what you do have, like an NVIDIA GPU. We've only tested it on Macs.

```text
Help me set up Caramel-2 and make something magical with it. Caramel-2 is a free, open source text-to-speech model that sounds like a real person talking. You handle the setup, I'll bring the ideas.

What it can do:
- Two English voices in one model, caramel-2-female and caramel-2-male, so two people can talk to each other.
- Six tones: normal, thinking, happy, excited, serious and shout.
- Pauses. Write <p:200>, <p:500> or <p:900> in the text for a short, medium or long one. They are hints, so the exact length varies.
- Hesitations and stutters. Type them the way people say them, like "um," or "I... I think so".
- Laughs and breaths. They come from the model when the line calls for them. There is no tag for them.
- A different take of the same line with another --seed. By default it makes four takes and keeps the cleanest. --best-of 1 makes one, about twice as fast.
- Streaming from Python, so audio starts playing while the rest is still being made. On an M3 Pro the first sound takes about 0.2 seconds.
- A local web page where I can type text, pick a voice and a tone, and hear it. Start it with .venv/bin/python web.py.
- It saves 48 kHz WAV files, and everything runs offline.

1. Look at my computer before you install anything. Caramel-2 is built for MacBooks and other Macs with Apple Silicon, and needs about 4 GB of free disk space.

2. Then talk to me, in one short message:
   - Tell me in a few friendly sentences what Caramel-2 can do, and that we can build something magical with it.
   - Give me three or four ideas. If you already know what I'm working on, fit them to that. Some starting points: a bedtime story with my kid's name in it, a phone call between two old friends, a tiny podcast about something I love, a voice for my app or game.
   - Ask me what topic I want to hear first, and whether I have something bigger in mind.
   - If this isn't a Mac with Apple Silicon, say so kindly. Explain that Caramel-2 is built for MacBooks and can be ported to other hardware, such as an NVIDIA GPU, and ask if I'd like you to do that.
   Wait for my answer. If I have no topic, pick a fun one yourself.

3. Set it up. On a Mac, check for git, uv and ffmpeg, and install any that are missing with Homebrew. Then run:
   git clone https://github.com/naklecha/caramel-2.git
   cd caramel-2
   uv venv --python 3.12 .venv
   uv pip install --python .venv/bin/python -r requirements.txt
   .venv/bin/hf download naklecha/caramel-2 config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors --local-dir weights
   The model is about 2.4 GB. Read README.md while it downloads.

   If I said yes to a port, get the code and the model the same way, but leave mlx out of the install. On Linux with an NVIDIA GPU, first try MLX's own CUDA build, mlx[cuda] at the version in requirements.txt. caramel.py may run on it with few changes. If that doesn't work, or on other hardware, rewrite the MLX parts in PyTorch. The whole model is in caramel.py and the weights are ordinary safetensors files. Nobody has tested Caramel-2 off a Mac yet, so tell me how it goes, and check that the speech is clear and says the right words before you call it done.

4. Make the first recording about my topic. Write a short script the way people really talk, with a hesitation, a pause or a change of tone where it fits, and use both voices if it suits the topic. Make each line its own file, one to three sentences long, since long text causes more mistakes. Write numbers out as words. For example:
   .venv/bin/python caramel.py --tone happy -o 01.wav "Wait, hold on... you actually got the apartment?"
   .venv/bin/python caramel.py --voice caramel-2-male -o 02.wav "I did. <p:500> I, um... I still can't believe it."
   Files are saved in generations/. Join the lines with ffmpeg and play the result for me, with afplay on a Mac. If a line sounds off, try another seed.

5. Ask me what I think and what we should make next, then help me build it. For anything with many lines, use CaramelEngine from Python so the model loads only once. Tell me where everything is installed and how to make it say anything I want.

If something fails, fix it and try again, or tell me exactly what is blocking you. Don't ask me to paste passwords, keys or tokens into this chat.
```

### or do it by hand

You need a Mac with Apple Silicon, about 4 GB of free disk space, and `uv` and `ffmpeg` (`brew install uv ffmpeg`).

```bash
git clone https://github.com/naklecha/caramel-2.git
cd caramel-2
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# download the model, about 2.4 GB
.venv/bin/hf download naklecha/caramel-2 config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors --local-dir weights
```

## make it talk

```bash
.venv/bin/python caramel.py "Hey, um... I'm Caramel. This is actually my voice."
```

That saves a WAV file in `generations/`. Here's the male voice, and a tone:

```bash
.venv/bin/python caramel.py --voice caramel-2-male "Wait, hold on... you actually got the apartment?"
.venv/bin/python caramel.py --tone happy "I can't believe you remembered."
```

## what you can change

| | what to write |
| --- | --- |
| voice | `--voice caramel-2-female` (default), `--voice caramel-2-male`, or any [custom voice](#custom-voices) |
| tone | `--tone normal`, `thinking`, `happy`, `excited`, `serious` or `shout` |
| hesitations | just type them, like `um,` or `I... I think so` |
| pauses | `<p:200>`, `<p:500>` or `<p:900>` in the text, for a short, medium or long pause |
| a different take | `--seed 42`, or any other number |
| speed | `--best-of 1` makes one take instead of four |
| file name | `-o hello.wav` |

The pauses are hints, not timers. We measured 145 takes and only 23 landed within 0.1 seconds of the number we asked for, so if the length matters, try a few seeds.

By default Caramel-2 makes four takes of every line and keeps the cleanest one.

## how fast it is

Measured on a MacBook Pro with an M3 Pro chip:

| text | audio | time to make it (default, four takes) | with `--best-of 1` |
| --- | ---: | ---: | ---: |
| 5 words | about 2 s | 4.5 s | 2.8 s |
| 14 words | about 3.5 s | 7.7 s | 3.5 s |
| 32 words | about 9 s | 17.7 s | 9.6 s |

So one take is ready in about the time it takes to play, and the default takes about twice as long.

If you stream it from Python, **you hear the first sound after about 0.2 seconds**, and it makes audio almost twice as fast as it plays. Streaming makes one quicker take, so it skips the "keep the cleanest one" step.

It used up to 5.3 GB of memory in these tests. Each time is the average of six runs, after the model has loaded.

## how good it is

We had each voice read 90 passages, almost 20,000 words in total. A speech recognizer wrote down what it heard, and we compared that with the original text. These are all first attempts, nothing was retried or picked by hand.

| | female | male | both |
| --- | ---: | ---: | ---: |
| words it got wrong | 3.06% | 4.13% | **3.60%** |
| naturalness (UTMOS, 1 to 5) | 3.70 | 3.78 | **3.74** |
| words per minute | 206 | 205 | 206 |

UTMOS is a model that predicts how natural a recording sounds to people. Higher is better.

Here's the same test split by what it was reading:

| | words tested | words it got wrong | naturalness |
| --- | ---: | ---: | ---: |
| scripted calls | 1,420 | 1.5% | 4.08 |
| essays | 5,756 | 1.6% | 3.32 |
| everyday calls | 2,552 | 1.6% | 3.80 |
| short exchanges | 990 | 2.1% | 3.81 |
| new conversations | 3,726 | 2.2% | 3.86 |
| long replies | 4,944 | 8.5% | 3.33 |
| numbers and letters | 304 | 10.2% | 3.89 |

### what it's bad at

- **Long replies.** They cause 59% of all the mistakes. Short exchanges do much better, so split long text into shorter pieces.
- **Numbers and letters.** It gets about 1 in 10 wrong, so listen back to phone numbers and codes.
- **Other languages.** It only speaks English.

We haven't compared it side by side with other voice models yet. "State-of-the-art" is what we believe after listening to it a lot, so [have a listen](https://cloudy.so/caramel) and decide for yourself.

## use it from python

```python
from caramel import CaramelEngine

engine = CaramelEngine()
path, seconds, took = engine.generate(
    "Honestly, you can make me say anything.",
    voice="caramel-2-female",
    style="happy",
)
```

To play audio while it's still being made, use `engine.stream(text, voice)`. It gives you chunks of 48 kHz mono audio.

## use it in your browser

```bash
.venv/bin/python web.py
```

Open http://127.0.0.1:7860, type some text, pick a voice and a tone, and press Generate. It works offline too.

## license

Apache 2.0. You can use it, change it, fine-tune it and sell things made with it. If you share the model or something built from it, keep the [LICENSE](LICENSE) and [NOTICE](NOTICE) files and credit [Cloudy](https://cloudy.so).
