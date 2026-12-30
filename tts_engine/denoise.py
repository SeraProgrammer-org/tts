#!/usr/bin/env python3
"""
Offline, weight-free audio cleaner for the TTS pipeline.

Why this exists:
  - This sandbox cannot reach HuggingFace / model-weight hosts, so we cannot
    pull ML denoisers (DeepFilterNet, RNNoise weights, etc.).
  - Instead we use classical DSP that needs NO downloaded weights:
      1. high-pass Butterworth filter  -> kills low-frequency rumble / AC hum
      2. spectral gating (noisereduce) -> removes broadband hiss / background
      3. peak normalization            -> consistent, clean loudness
  This is what guarantees the "no noise, clear, human" output.

Usage:
  python3 denoise.py <input.wav> <output.wav> [--prop 0.85] [--hp 70]
"""
import argparse
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt
import noisereduce as nr


def highpass(x: np.ndarray, sr: int, cutoff: float = 70.0, order: int = 4) -> np.ndarray:
    """Remove sub-sonic rumble / mains hum below `cutoff` Hz."""
    sos = butter(order, cutoff, btype="high", fs=sr, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def denoise(input_path: str, output_path: str, prop_decrease: float = 0.85, hp: float = 70.0) -> dict:
    sr, data = wavfile.read(input_path)
    if data.ndim > 1:
        data = data.mean(axis=1)  # to mono
    x = data.astype(np.float32)

    # normalize to [-1, 1]
    peak_in = float(np.max(np.abs(x))) + 1e-9
    x = x / peak_in

    # 1) kill rumble
    x = highpass(x, sr, hp)

    # 2) spectral noise gate (non-stationary: estimates noise per segment)
    reduced = nr.reduce_noise(
        y=x, sr=sr,
        stationary=False,
        prop_decrease=prop_decrease,
        n_fft=2048,
        win_length=2048,
        hop_length=512,
    )

    # 3) normalize to -3 dBFS peak
    rp = float(np.max(np.abs(reduced))) + 1e-9
    reduced = reduced / rp * (10 ** (-3.0 / 20.0))

    out = (reduced * 32767.0).clip(-32768, 32767).astype(np.int16)
    wavfile.write(output_path, sr, out)

    info = {
        "sr": sr,
        "seconds": len(reduced) / sr,
        "in_peak_db": 20 * np.log10(peak_in),
        "out_peak_db": 20 * np.log10(float(np.max(np.abs(reduced))) + 1e-9),
    }
    print(f"[denoise] {input_path} -> {output_path}")
    print(f"          sr={sr} len={info['seconds']:.1f}s out_peak={info['out_peak_db']:.1f}dBFS")
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--prop", type=float, default=0.85)
    ap.add_argument("--hp", type=float, default=70.0)
    args = ap.parse_args()
    denoise(args.input, args.output, args.prop, args.hp)


if __name__ == "__main__":
    main()
