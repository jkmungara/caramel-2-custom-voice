"""Rough voice-quality proxies for WAV/MP3 files: how clean or raspy a take is.

    python tools/bench/voice_metrics.py generations/*.wav

Per file:
  hnr        harmonic-to-noise proxy (median normalized autocorrelation peak in voiced
             frames, 80-3400 Hz band). Higher = clearer, lower = rougher / raspier.
  fry_frac   share of voiced frames whose pitch period looks like vocal fry (< 79 Hz).
  hf_db      energy 5-12 kHz relative to 100 Hz-5 kHz in voiced frames.
  flatness   median spectral flatness 1-4 kHz. Higher = noisier / breathier.

These are proxies, not a listening test. Compare many takes (several seeds) per setting
rather than single files; one take can vary a lot.
"""

import subprocess
import sys

import numpy as np
from scipy import signal

SR = 48000


def load(path: str) -> np.ndarray:
    pcm = subprocess.check_output(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path,
                                   "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"])
    return np.frombuffer(pcm, "<f4").astype(np.float32)


def frames(x, win, hop):
    n = (len(x) - win) // hop + 1
    return np.lib.stride_tricks.as_strided(x, (n, win), (x.strides[0] * hop, x.strides[0]))


def metrics(w: np.ndarray) -> dict:
    win, hop, nfft = int(0.03 * SR), int(0.01 * SR), 4096
    band = signal.sosfilt(signal.butter(3, [80, 3400], btype="bandpass", fs=SR, output="sos"), w).astype(np.float32)
    fr = frames(band, win, hop)
    rms = np.sqrt((fr ** 2).mean(1))
    voiced = rms > max(0.012, 0.25 * np.percentile(rms, 90))
    v = fr[voiced] - fr[voiced].mean(1, keepdims=True)
    sp = np.fft.rfft(v, n=nfft, axis=1)
    ac = np.fft.irfft(np.abs(sp) ** 2, n=nfft, axis=1)
    lo, hi = int(SR / 400), int(SR / 65)
    r = ac[:, lo:hi] / (ac[:, :1] + 1e-8)
    hnr = float(np.median(r.max(1)))
    fry = float(np.mean(r.argmax(1) + lo > int(SR / 79)))
    W = frames(np.ascontiguousarray(w), win, hop)[voiced]
    S = np.abs(np.fft.rfft(W * np.hanning(win), axis=1)) ** 2
    f = np.fft.rfftfreq(win, 1 / SR)
    hf = float(10 * np.log10(S[:, (f >= 5000) & (f < 12000)].sum() / S[:, (f >= 100) & (f < 5000)].sum()))
    m = (f >= 1000) & (f < 4000)
    flat = float(np.median(np.exp(np.log(S[:, m] + 1e-12).mean(1)) / (S[:, m].mean(1) + 1e-12)))
    return {"hnr": round(hnr, 3), "fry_frac": round(fry, 3), "hf_db": round(hf, 2), "flatness": round(flat, 4)}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for p in sys.argv[1:]:
        m = metrics(load(p))
        print(f"{p}: hnr {m['hnr']:.3f}  fry {m['fry_frac']:.3f}  hf {m['hf_db']:.1f} dB  flatness {m['flatness']:.4f}")
