"""Encode a reference recording into Caramel-2 audio latents.

Caramel-2's vocoder is the decoder half of the VoxCPM2 audio VAE (same weights), so the
VoxCPM2 encoder produces latents Caramel-2 understands. This script:

  1. decodes the input with ffmpeg to 16 kHz mono,
  2. brings it to a target loudness (default -20 LUFS) with one linear gain, capped so
     the peak stays at or below -1 dBFS,
  3. trims leading and trailing silence (keeps 0.1 s),
  4. left-pads to whole patches and runs the VAE encoder,
  5. saves an array of shape (patches, 4, 64) for build_voice.py.

Runs in its own environment with PyTorch (see requirements.txt); Caramel-2 itself does not
need PyTorch.

    python encode_reference.py speaker.mp3 speaker.npy --vae audiovae.pth
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio_vae_v2 import AudioVAE, AudioVAEConfig  # noqa: E402

SR = 16000
PATCH = 4


def integrated_lufs(path: str) -> float:
    log = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-i", path, "-af", "ebur128", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    found = re.findall(r"I:\s+(-?[\d.]+) LUFS", log)
    if not found:
        raise SystemExit(f"could not measure loudness of {path}")
    return float(found[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", help="reference recording (any format ffmpeg reads)")
    ap.add_argument("out", help="output .npy with latents")
    ap.add_argument("--vae", default=str(Path(__file__).resolve().parent / "audiovae.pth"),
                    help="VoxCPM2 audiovae.pth (default: next to this script)")
    ap.add_argument("--target-lufs", type=float, default=-20.0, help="loudness before encoding (default -20)")
    ap.add_argument("--max-seconds", type=float, default=None, help="use only the first N seconds")
    args = ap.parse_args()

    gain_db = args.target_lufs - integrated_lufs(args.audio)
    pcm = subprocess.check_output(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", args.audio,
                                   "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"])
    audio = np.frombuffer(pcm, "<f4").astype(np.float32)
    if args.max_seconds:
        audio = audio[: int(args.max_seconds * SR)]
    peak = float(np.abs(audio).max()) or 1.0
    gain = min(10 ** (gain_db / 20), 10 ** (-1 / 20) / peak)
    audio = audio * gain

    env = np.convolve(np.abs(audio), np.ones(160) / 160, mode="same")
    voiced = np.where(env > 10 ** (-40 / 20))[0]
    if len(voiced) == 0:
        raise SystemExit("no speech found above -40 dBFS")
    audio = audio[max(0, voiced[0] - SR // 10): min(len(audio), voiced[-1] + SR // 10)]

    vae = AudioVAE(AudioVAEConfig()).eval()
    state = torch.load(args.vae, map_location="cpu", weights_only=True)
    vae.load_state_dict(state.get("state_dict", state), strict=True)

    x = torch.from_numpy(np.ascontiguousarray(audio))[None]
    patch_len = PATCH * vae.chunk_size
    if x.shape[1] % patch_len:
        x = torch.nn.functional.pad(x, (patch_len - x.shape[1] % patch_len, 0))
    with torch.inference_mode():
        z = vae.encode(x, SR)[0]  # (64, frames)
    feat = z.view(z.shape[0], -1, PATCH).permute(1, 2, 0).numpy().astype(np.float32)
    np.save(args.out, feat)
    print(f"gain {20 * np.log10(gain):+.1f} dB, {len(audio) / SR:.2f} s after trimming -> {feat.shape[0]} patches -> {args.out}")


if __name__ == "__main__":
    main()
