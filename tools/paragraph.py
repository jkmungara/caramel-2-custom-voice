"""Speak a whole paragraph in one or more voices and tones.

Caramel-2 makes more mistakes on long text, so the paragraph is split into sentences, each
sentence is generated on its own, and the takes are joined with a short gap. Output is WAV,
or MP3 when the name ends in .mp3 (needs ffmpeg).

    python tools/paragraph.py "Your paragraph..." --voice siren --style happy -o lake.mp3
    python tools/paragraph.py --file story.txt --voice caramel-2-female Hope --style normal serious

With several voices or tones, one file per combination is written as
<stem>_<voice>_<style><suffix>. Files go to generations/ unless -o is an absolute path.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import caramel as C  # noqa: E402


def split_sentences(text: str):
    text = re.sub(r"\s+", " ", text.strip())
    # split after . ! ? (not inside "..."), keep pause tags with their sentence
    parts = re.split(r"(?<=[.!?])(?<!\.\.\.)\s+(?=[A-Z<\"'])", text)
    return [p for p in (s.strip() for s in parts) if p]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="?", help="paragraph text (or use --file)")
    ap.add_argument("--file", help="read the paragraph from a text file")
    ap.add_argument("--voice", nargs="+", default=[C.VOICES[0]], help="one or more voices")
    ap.add_argument("--style", nargs="+", default=["normal"], help="one or more tones")
    ap.add_argument("--seed", type=int, default=697)
    ap.add_argument("--schedule", default="cosine125_180", choices=tuple(C.SCHEDULES))
    ap.add_argument("--best-of", type=int, default=4, choices=(1, 2, 3, 4))
    ap.add_argument("--gap", type=float, default=0.25, help="seconds of silence between sentences")
    ap.add_argument("-o", "--output", default="paragraph.wav", help="output name (.wav or .mp3)")
    args = ap.parse_args()

    text = Path(args.file).read_text() if args.file else args.text
    if not text or not text.strip():
        ap.error("give the paragraph as an argument or with --file")
    sentences = split_sentences(text)
    out = Path(args.output)
    out = out if out.is_absolute() else C.OUT_DIR / out.name
    out.parent.mkdir(parents=True, exist_ok=True)

    engine = C.CaramelEngine()
    gap = np.zeros(int(args.gap * C.SAMPLE_RATE), dtype=np.float32)
    tmp = C.OUT_DIR / ".paragraph_part.wav"
    many = len(args.voice) * len(args.style) > 1
    for voice in args.voice:
        for style in args.style:
            parts, took = [], 0.0
            for s in sentences:
                p, _, t = engine.generate(s, voice=voice, style=style, seed=args.seed, schedule=args.schedule,
                                          best_of=args.best_of, output=tmp)
                parts += [sf.read(str(p), dtype="float32")[0], gap]
                took += t
            wav = np.concatenate(parts[:-1])
            dest = out.with_name(f"{out.stem}_{voice}_{style}{out.suffix}") if many else out
            if dest.suffix.lower() == ".mp3":
                wav_tmp = dest.with_suffix(".tmp.wav")
                sf.write(str(wav_tmp), wav, C.SAMPLE_RATE, subtype="PCM_24")
                subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(wav_tmp),
                                "-codec:a", "libmp3lame", "-q:a", "2", str(dest)], check=True)
                wav_tmp.unlink()
            else:
                sf.write(str(dest), wav, C.SAMPLE_RATE, subtype="PCM_24")
            print(f"{dest}  {len(wav) / C.SAMPLE_RATE:.1f}s audio, {len(sentences)} sentences, made in {took:.1f}s")
    tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
