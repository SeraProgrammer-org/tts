#!/usr/bin/env python3
"""
Munmun Voice — offline Bengali TTS built from Dr. Munmun Jahan's 81-minute lecture.

Three synthesis modes:
  auto   (default) unit-selects Dr. Munmun's real recorded Bengali words from a
         4,500-word voice bank, and fills gaps with an offline Bengali neural
         voice (Shobdo Voice v2 Pro, Bangladeshi female) so ANY text is speakable.
  munmun concatenative only — 100% her recorded voice, unknown words skipped.
  neural fluent Bengali neural TTS (4 voice options) — no concatenation artifacts.

The voice bank is produced by build_voicebank.py: Bengali ASR + CTC word-level
alignment + speaker-embedding filtering of Munmun.mp3 + per-unit denoising.

Usage:
  python3 munmun_voice.py say "আজ আমরা মেয়েদের মন নিয়ে কথা বলব" --mode auto
  python3 munmun_voice.py say "..." --mode neural --voice bd_female --out out.wav
  python3 munmun_voice.py stats
  python3 munmun_voice.py build [limit_sec]   # legacy English prototype builder
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = ROOT / "work"
SR = 16000
BENGALI_RE = re.compile(r"[\u0980-\u09ff]")
TOKEN_RE = re.compile(r"[\u0980-\u09ffA-Za-z0-9\u09e6-\u09ef']+|[।.!?,;:]|\s+")
_FFMPEG = None


def ffmpeg() -> str:
    global _FFMPEG
    if _FFMPEG is None:
        import imageio_ffmpeg
        _FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
    return _FFMPEG


def nfc(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    return (s.replace("\u09a1\u09bc", "\u09dc")
             .replace("\u09a2\u09bc", "\u09dd")
             .replace("\u09af\u09bc", "\u09df"))


def decode_opus(path: Path, sr: int = SR) -> np.ndarray:
    cmd = [ffmpeg(), "-v", "error", "-i", str(path), "-f", "s16le",
           "-ac", "1", "-ar", str(sr), "-"]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def edit_dist(a: str, b: str, max_d: int = 2) -> int:
    """Bounded Levenshtein distance (returns max_d + 1 if larger)."""
    if abs(len(a) - len(b)) > max_d:
        return max_d + 1
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        lo = max(1, i - max_d)
        hi = min(len(b), i + max_d)
        for j in range(lo, hi + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (0 if ca == b[j - 1] else 1))
        if min(cur[lo:hi + 1]) > max_d:
            return max_d + 1
        prev = cur
    return prev[-1]


def crossfade(pieces: list[tuple[np.ndarray, float]], sr: int = SR,
              xf: float = 0.022) -> np.ndarray:
    """Concatenate (waveform, trailing_pause_sec) entries with short crossfades."""
    out = np.zeros(0, dtype=np.float32)
    xf_n = max(1, int(xf * sr))
    for i, (c, pause) in enumerate(pieces):
        c = np.asarray(c, dtype=np.float32)
        if len(c) == 0:
            continue
        # edge fades prevent clicks
        f = min(int(0.008 * sr), len(c) // 4)
        if f > 2:
            ramp = np.linspace(0, 1, f, dtype=np.float32)
            c[:f] *= ramp
            c[-f:] *= ramp[::-1]
        if len(out) > xf_n and len(c) > xf_n:
            ov = min(xf_n, len(out) // 2, len(c) // 2)
            a = np.linspace(1, 0, ov, dtype=np.float32)
            b = np.linspace(0, 1, ov, dtype=np.float32)
            out[-ov:] = out[-ov:] * a + c[:ov] * b
            out = np.concatenate([out, c[ov:]])
        else:
            out = np.concatenate([out, c])
        if pause > 0 and i < len(pieces) - 1:
            out = np.concatenate([out, np.zeros(int(pause * sr), dtype=np.float32)])
    return out


class MunmunVoice:
    def __init__(self, threads: int = 2):
        self.sr = SR
        self.meta_bn = json.loads((HERE / "index_bn.json").read_text(encoding="utf-8"))
        self.index_bn: dict[str, list[dict]] = self.meta_bn["words"]
        self.corpus_bn = decode_opus(HERE / "corpus_bn.opus")
        self.index_en: dict[str, list[list[int]]] = {}
        self.corpus_en: np.ndarray | None = None
        if (HERE / "index_en.json").exists() and (HERE / "corpus.opus").exists():
            m = json.loads((HERE / "index_en.json").read_text(encoding="utf-8"))
            self.index_en = m.get("index", {})
            self.corpus_en = decode_opus(HERE / "corpus.opus")
        self._neural = None
        self._threads = threads
        self._fuzzy_cache: dict[str, str | None] = {}

    @property
    def neural(self):
        if self._neural is None:
            from neural_voice import NeuralBengaliTTS
            self._neural = NeuralBengaliTTS(threads=self._threads)
        return self._neural

    def stats(self) -> dict:
        return {
            "unique_bengali_words": len(self.index_bn),
            "bengali_units": sum(len(v) for v in self.index_bn.values()),
            "bengali_corpus_seconds": round(len(self.corpus_bn) / self.sr, 1),
            "unique_english_words": len(self.index_en),
            "source_minutes": round(self.meta_bn.get("source_seconds", 0) / 60, 1),
        }

    def _fuzzy(self, word: str) -> str | None:
        """Very conservative typo repair: only for long words, exact first 2 chars, distance 1."""
        if len(word) < 7:
            return None
        if word in self._fuzzy_cache:
            return self._fuzzy_cache[word]
        best = None
        for cand in self.index_bn:
            if not cand or abs(len(cand) - len(word)) > 1:
                continue
            if cand[:2] != word[:2]:
                continue
            if edit_dist(word, cand, 1) == 1:
                best = cand
                break
        self._fuzzy_cache[word] = best
        return best

    def lookup(self, word: str, rng: random.Random, allow_fuzzy: bool = False) -> np.ndarray | None:
        w = nfc(word.lower())
        cands = self.index_bn.get(w)
        if not cands and allow_fuzzy and BENGALI_RE.search(w):
            key = self._fuzzy(w)
            cands = self.index_bn.get(key) if key else None
        if cands:
            # weight by speaker similarity & natural duration, pick among top few
            scored = sorted(cands, key=lambda u: u["sim"] - abs(u["dur"] - 0.35), reverse=True)
            pool = scored[:min(6, len(scored))]
            u = rng.choice(pool)
            s = int(u["start"] * self.sr)
            e = s + int(u["dur"] * self.sr)
            return self.corpus_bn[s:min(e, len(self.corpus_bn))].copy()
        if w in self.index_en and self.corpus_en is not None:
            segs = self.index_en[w]
            s, e = rng.choice(segs)
            return self.corpus_en[s:min(e, len(self.corpus_en))].copy()
        return None

    def coverage(self, text: str) -> dict:
        toks = [t for t in TOKEN_RE.findall(text) if t and not t.isspace()
                and t not in "।.!?,;:"]
        found = sum(1 for t in toks if nfc(t.lower()) in self.index_bn)
        return {"total_words": len(toks), "in_voice_bank": found,
                "coverage": round(found / max(1, len(toks)), 3)}

    def synthesize(self, text: str, mode: str = "auto", voice: str = "bd_female",
                   speed: float = 1.0, seed: int | None = None,
                   allow_fuzzy: bool = False) -> tuple[np.ndarray, dict]:
        text = nfc(text.strip())
        if not text:
            return np.zeros(1, dtype=np.float32), {"words": 0, "units": 0, "neural_runs": 0}
        if mode == "neural":
            wav = self.neural.speak(text, voice=voice, speed=speed, sr=self.sr)
            return wav, {"mode": "neural", "voice": voice, "words": self.coverage(text)["total_words"],
                         "units": 0, "neural_runs": 1}

        rng = random.Random(seed)
        tokens = [t for t in TOKEN_RE.findall(text) if t]
        pieces: list[tuple[np.ndarray, float]] = []
        missing: list[str] = []
        units = 0
        neural_runs = 0

        def flush_missing():
            nonlocal missing, neural_runs
            if not missing:
                return
            chunk = " ".join(missing)
            try:
                wav = self.neural.speak(chunk, voice=voice, speed=speed, sr=self.sr)
                # loudness-match the neural voice to Dr. Munmun's denoised units
                rms = float(np.sqrt(np.mean(wav ** 2)) + 1e-9)
                wav = wav * min(1.4, 0.088 / rms)
                pk = float(np.max(np.abs(wav)) + 1e-9)
                if pk > 0.88:
                    wav *= 0.88 / pk
                pieces.append((wav, 0.045))
                neural_runs += 1
            except Exception as exc:
                print(f"[warn] neural fallback failed for {chunk!r}: {exc}", file=sys.stderr)
            missing = []

        for tok in tokens:
            if tok.isspace():
                continue
            if tok in "।.!?,;:":
                flush_missing()
                if pieces:
                    pause = 0.34 if tok == "।" else 0.20
                    # append silence as its own piece
                    pieces.append((np.zeros(1, dtype=np.float32), pause))
                continue
            unit = self.lookup(tok, rng, allow_fuzzy=allow_fuzzy)
            if unit is not None:
                flush_missing()
                pieces.append((unit, 0.028))
                units += 1
            elif mode == "auto":
                missing.append(tok)
        flush_missing()

        out = crossfade(pieces, self.sr)
        if len(out) == 0:
            return np.zeros(1, dtype=np.float32), {"mode": mode, "words": 0, "units": 0, "neural_runs": 0}
        peak = float(np.max(np.abs(out))) + 1e-9
        out = out / peak * (10 ** (-3.0 / 20.0))
        cov = self.coverage(text)
        info = {"mode": mode, "units": units, "neural_runs": neural_runs,
                "seconds": round(len(out) / self.sr, 2), **cov}
        return out, info


# ---------------- legacy English prototype builder (kept for compatibility) ----------------
def highpass(x, sr, cutoff=70.0, order=4):
    from scipy.signal import butter, sosfilt
    sos = butter(order, cutoff, btype="high", fs=sr, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def denoise_array(x, sr, prop=0.85):
    import noisereduce as nr
    x = np.asarray(x, dtype=np.float32)
    x = x / (float(np.max(np.abs(x))) + 1e-9)
    x = highpass(x, sr)
    red = nr.reduce_noise(y=x, sr=sr, stationary=False, prop_decrease=prop,
                          n_fft=1024, win_length=1024, hop_length=256)
    return red / (float(np.max(np.abs(red))) + 1e-9) * (10 ** (-3.0 / 20.0))


def build_legacy(wav16_path, transcript_path, limit_sec=None):
    """Original partial-transcript English prototype builder (superseded by build_voicebank.py)."""
    raise SystemExit("Use `python3 build_voicebank.py` to build the full Bengali voice bank.")


def save_wav(path: Path, x: np.ndarray, sr: int = SR):
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, sr, (x * 32767).clip(-32768, 32767).astype(np.int16))


def main():
    ap = argparse.ArgumentParser(description="Munmun Voice offline Bengali TTS")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("say")
    p.add_argument("text", nargs="?", default="আজ আমরা মেয়েদের মন নিয়ে কথা বলব।")
    p.add_argument("--mode", choices=["auto", "munmun", "neural"], default="auto")
    p.add_argument("--voice", choices=["bd_female", "bd_male", "in_female", "in_male"],
                   default="bd_female")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--out", default=str(WORK / "out.wav"))
    p.add_argument("--mp3", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--fuzzy", action="store_true", help="conservative typo repair for long words")
    sub.add_parser("stats")
    p2 = sub.add_parser("build")
    p2.add_argument("limit_sec", nargs="?", type=int, default=1200)
    args = ap.parse_args()

    if args.cmd == "stats":
        print(json.dumps(MunmunVoice().stats(), indent=2, ensure_ascii=False))
        return
    if args.cmd == "build":
        raise SystemExit("Use `python3 build_voicebank.py` for the full Bengali voice bank "
                         "(ASR + alignment + speaker filtering).")
    voice = MunmunVoice()
    wav, info = voice.synthesize(args.text, mode=args.mode, voice=args.voice,
                                 speed=args.speed, seed=args.seed,
                                 allow_fuzzy=args.fuzzy)
    out = Path(args.out)
    save_wav(out, wav)
    print(f"[say] {out}  ({len(wav) / SR:.2f}s)  {json.dumps(info, ensure_ascii=False)}")
    if args.mp3:
        subprocess.run([ffmpeg(), "-y", "-v", "error", "-i", str(out), args.mp3], check=True)
        print(f"[say] {args.mp3}")


if __name__ == "__main__":
    main()
