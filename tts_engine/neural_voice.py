#!/usr/bin/env python3
"""Offline Bengali neural TTS (Shobdo Voice v2 Pro, Apache-2.0).

Bundled ONNX runtime vendored from github.com/muhib-karim/shobdo.
Supports 4 Bengali voices and Banglish / English code-mixed input.
"""
from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))

MODEL = HERE / "models" / "shobdo-voice-v2-pro-int8.onnx"
VOICES = {
    "bd_female": "Bangladeshi female",
    "bd_male": "Bangladeshi male",
    "in_female": "Indian female",
    "in_male": "Indian male",
}


class NeuralBengaliTTS:
    def __init__(self, threads: int = 2):
        from shobdo import VoiceONNX
        self._engine = VoiceONNX(MODEL, threads=threads)

    def speak(self, text: str, voice: str = "bd_female", speed: float = 1.0,
              sr: int = 16000) -> np.ndarray:
        """Return float32 mono waveform at `sr` Hz."""
        if voice not in VOICES:
            voice = "bd_female"
        out = HERE.parent / "work" / "_neural_tmp.wav"
        out.parent.mkdir(parents=True, exist_ok=True)
        self._engine.speak_to_wav(text, str(out), voice=voice, speed=speed)
        src_sr, data = wavfile.read(out)
        x = data.astype(np.float32) / 32768.0
        if data.ndim > 1:
            x = x.mean(axis=1)
        if src_sr != sr:
            from math import gcd
            g = gcd(src_sr, sr)
            x = resample_poly(x, sr // g, src_sr // g).astype(np.float32)
        return x


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Bengali neural TTS (Shobdo Voice v2 Pro)")
    ap.add_argument("text")
    ap.add_argument("--voice", choices=list(VOICES), default="bd_female")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--out", default=str(HERE.parent / "work" / "neural_out.wav"))
    args = ap.parse_args()
    tts = NeuralBengaliTTS()
    wav = tts.speak(args.text, voice=args.voice, speed=args.speed)
    wavfile.write(args.out, 16000, (wav * 32767).clip(-32768, 32767).astype(np.int16))
    print(f"wrote {args.out} ({len(wav) / 16000:.2f}s, voice={args.voice})")


if __name__ == "__main__":
    main()
