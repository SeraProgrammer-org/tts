#!/usr/bin/env python3
"""
Build a Bengali voice bank of Dr. Munmun Jahan from Munmun.mp3 (81 min).

Pipeline (100% offline, no cloud APIs, no manual transcript required):
  1. Decode source audio to 16 kHz mono.
  2. Shobdo Ear (Bengali streaming CTC ASR) transcribes the whole lecture in
     short chunks and returns per-frame CTC log-probabilities.
  3. Monotonic CTC Viterbi alignment maps the recognised pieces to 80 ms frames,
     giving word-level start/end timestamps for every Bengali word she speaks.
  4. Shobdo Echo (speaker embedding) clusters 4 s windows, finds the dominant
     speaker (Dr. Munmun), and scores each word slice so the podcast host / bgm
     can be filtered out.
  5. Selected word units are high-pass filtered, noise-gated, loudness matched,
     packed into a compact Opus corpus, and written to index_bn.json.

Usage:
  python3 tts_engine/build_voicebank.py [--max-minutes 81] [--threads 4]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import unicodedata
import wave
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE / "vendor"))

from shobdo.ear import EarONNX                     # noqa: E402
from shobdo.echo import EchoONNX                   # noqa: E402
from shobdo_echo.config import cosine_similarity_py  # noqa: E402
from shobdo_ear.frontend import (                  # noqa: E402
    LOG_FLOOR, SR as EAR_SR, extract_log_mel, resample_fir,
)

FRAME_SEC = 0.08          # Ear CTC output stride: 8 mel frames * 160 samples / 16 kHz
BENGALI_RE = re.compile(r"[\u0980-\u09ff]")
WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def get_ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def ensure_wav(src_mp3: Path, dst_wav: Path, sr: int = 16000) -> Path:
    if dst_wav.exists() and dst_wav.stat().st_size > 1_000_000:
        return dst_wav
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [get_ffmpeg(), "-y", "-loglevel", "error", "-i", str(src_mp3),
           "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(dst_wav)]
    subprocess.run(cmd, check=True)
    return dst_wav


def load_audio(path: Path) -> np.ndarray:
    sr, data = wavfile.read(path)
    if sr != 16000:
        raise ValueError(f"expected 16 kHz mono wav, got {sr} Hz")
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data.astype(np.float32) / 32768.0


def nfc(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    return s.replace("\u09a1\u09bc", "\u09dc").replace("\u09a2\u09bc", "\u09dd").replace("\u09af\u09bc", "\u09df")


def ctc_viterbi(log_probs: np.ndarray, tokens: list[int], blank: int = 0) -> list[tuple[int, int]]:
    """Align collapsed CTC token sequence to frames; return (token, frame) pairs."""
    T, V = log_probs.shape
    K = len(tokens)
    if K == 0:
        return []
    # dp[k] = best log score ending at previous frame having emitted k tokens.
    # At each frame we either emit blank (stay at k) or token k (advance to k+1).
    NEG = -1e30
    dp = np.full(K + 1, NEG, dtype=np.float64)
    dp[0] = 0.0
    back = np.zeros((T, K + 1), dtype=np.int8)  # 0 = emit blank/stay, 1 = emit token k-1
    lp = log_probs.astype(np.float64)
    tok_row = lp[:, np.asarray(tokens, dtype=np.int64)]
    blank_row = lp[:, blank]
    for t in range(T):
        prev = dp
        stay = prev + blank_row[t]
        adv = prev[:-1] + tok_row[t]     # k -> k+1 emitting tokens[k]
        cand = stay.copy()
        take = adv > stay[1:]
        cand[1:] = np.where(take, adv, stay[1:])
        back[t, 1:] = take.astype(np.int8)
        dp = cand
    k = K
    pairs: list[tuple[int, int]] = []
    for t in range(T - 1, -1, -1):
        if k > 0 and back[t, k]:
            k -= 1
            pairs.append((tokens[k], t))
    pairs.reverse()
    return pairs


def pieces_to_words(pairs: list[tuple[int, int]], pieces: list[str], offset: float,
                    chunk_dur: float) -> list[dict]:
    """Group aligned pieces into word spans, splitting on the '▁' word marker."""
    words: list[dict] = []
    cur_pieces: list[str] = []
    cur_start: float | None = None
    cur_end: float = 0.0

    def flush():
        nonlocal cur_pieces, cur_start, cur_end
        if cur_pieces and cur_start is not None:
            txt = nfc("".join(cur_pieces).replace("\u2581", " ")).strip()
            txt = " ".join(txt.split())
            if txt:
                words.append({"text": txt,
                              "start": round(offset + cur_start * FRAME_SEC, 3),
                              "end": round(min(chunk_dur, offset + cur_end * FRAME_SEC), 3)})
        cur_pieces, cur_start, cur_end = [], None, 0.0

    for tid, frame in pairs:
        p = pieces[tid]
        if "\u2581" in p:
            parts = p.split("\u2581")
            if parts[0]:
                if cur_start is None:
                    cur_start = float(frame)
                cur_end = float(frame) + 1.0
                cur_pieces.append(parts[0])
            for part in parts[1:]:
                flush()
                if part:
                    cur_start = float(frame)
                    cur_end = float(frame) + 1.0
                    cur_pieces.append(part)
            continue
        if cur_start is None:
            cur_start = float(frame)
        cur_end = float(frame) + 1.0
        cur_pieces.append(p)
    flush()
    return words


def mel_features(samples: np.ndarray, meta: dict) -> np.ndarray:
    import math as _m
    if len(samples) < 400:
        return np.zeros((0, int(meta["n_mels"])), dtype=np.float32)
    # fast C path via shobdo._core.fast_log_mel_80 (pure numpy fallback otherwise)
    from shobdo._core import fast_log_mel_80
    mv = np.asarray(meta.get("mel_mean", []), dtype=np.float32)
    iv = np.asarray(meta.get("mel_inv_std", []), dtype=np.float32)
    res = fast_log_mel_80(samples.tolist(), mean=mv.tolist() if len(mv) else None,
                          inv_std=iv.tolist() if len(iv) else None)
    if res is not None:
        mat, _ = res
        return np.asarray(mat, dtype=np.float32)
    frames, _ = extract_log_mel(samples.tolist(), mean=mv.tolist() if len(mv) else None,
                                inv_std=iv.tolist() if len(iv) else None)
    return np.asarray(frames, dtype=np.float32)


def _ear_log_probs_fast(ear: EarONNX, samples: np.ndarray) -> np.ndarray:
    meta = ear.meta
    mel = mel_features(samples, meta)
    raw_len = len(mel)
    if raw_len == 0:
        return np.zeros((0, len(ear.pieces)), dtype=np.float32)
    pad_vec = np.full((mel.shape[1],), math.log(LOG_FLOOR), dtype=np.float32)
    chunk_frames = int(meta.get("chunk_mel_frames", 32))
    caches = ear.reset_caches()
    rows = []
    for st in range(0, raw_len, chunk_frames):
        chunk = mel[st:st + chunk_frames]
        if len(chunk) < chunk_frames:
            chunk = np.concatenate([chunk, np.broadcast_to(pad_vec[None, :],
                                    (chunk_frames - len(chunk), mel.shape[1]))], axis=0)
        outs = ear.session.run(None, {"mel": chunk[None, :, :], **caches})
        out_idx = {n: i for i, n in enumerate(ear._output_names)}
        lp = outs[out_idx.get("log_probs", 0)][0]
        caches = {k: outs[out_idx.get(f"next_{k}", i + 1)] for i, k in enumerate(ear._cache_names)}
        rows.append(lp)
    lp_all = np.concatenate(rows, axis=0)
    return lp_all[:max(raw_len // 8, 1)]


def dominant_speaker_ref(echo: EchoONNX, audio: np.ndarray, n_windows: int = 80) -> np.ndarray:
    """Two-cluster speaker diarisation over 4 s windows; return dominant centroid."""
    total = len(audio) / 16000.0
    step = max(4.0, total / max(n_windows, 1))
    embs = []
    for t in np.arange(0, max(0.0, total - 4.0), step):
        seg = audio[int(t * 16000):int((t + 4.0) * 16000)]
        if len(seg) >= 16000 * 2:
            embs.append(np.asarray(echo.embed_audio(seg, sample_rate=16000), dtype=np.float32))
    X = np.stack(embs)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    # 2-means on unit sphere, multiple restarts
    rng = np.random.default_rng(42)
    best = None
    for _ in range(8):
        c = X[rng.choice(len(X), 2, replace=False)]
        for _ in range(25):
            sims = X @ c.T
            lab = sims.argmax(axis=1)
            nc = np.stack([X[lab == k].mean(axis=0) for k in range(2)])
            nc /= np.linalg.norm(nc, axis=1, keepdims=True) + 1e-9
            if np.allclose(c, nc, atol=1e-5):
                break
            c = nc
        score = float(((X @ c.T).max(axis=1)).sum())
        if best is None or score > best[0]:
            best = (score, c, lab)
    _, c, lab = best
    k = int(np.bincount(lab, minlength=2).argmax())
    ref = c[k]
    print(f"[speaker] {len(X)} windows, cluster sizes {np.bincount(lab, minlength=2).tolist()}, "
          f"dominant={k} ref norm={np.linalg.norm(ref):.3f}", flush=True)
    return ref


def denoise_unit(x: np.ndarray, hp_sos) -> np.ndarray:
    """Highpass + gentle stationary spectral gate + RMS loudness match."""
    x = sosfilt(hp_sos, x).astype(np.float32)
    # short-time noise gate using 20 ms frames
    n = len(x)
    win = 320
    hop = 160
    if n < win * 2:
        return x
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop].copy()
    energy = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    floor = float(np.percentile(energy, 15))
    gate = np.clip((energy - floor * 1.15) / (floor * 2.0 + 1e-9), 0.15, 1.0)
    # smooth gate envelope
    gate = np.convolve(gate, np.ones(3, dtype=np.float32) / 3, mode="same")
    env = np.interp(np.arange(n), np.arange(len(gate)) * hop + win // 2, gate).astype(np.float32)
    y = x * env
    rms = float(np.sqrt(np.mean(y ** 2)) + 1e-9)
    target_rms = 0.065
    y *= min(4.0, target_rms / rms)
    peak = float(np.max(np.abs(y)) + 1e-9)
    if peak > 0.85:
        y *= 0.85 / peak
    # 8 ms fade in/out to avoid clicks
    fade = min(int(0.008 * 16000), n // 4)
    if fade > 1:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        y[:fade] *= ramp
        y[-fade:] *= ramp[::-1]
    return y


def encode_opus(wav_path: Path, opus_path: Path, bitrate: str = "32k") -> None:
    cmd = [get_ffmpeg(), "-y", "-loglevel", "error", "-i", str(wav_path),
           "-c:a", "libopus", "-b:a", bitrate, "-ar", "16000", "-ac", "1", str(opus_path)]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-minutes", type=float, default=81.1)
    ap.add_argument("--chunk", type=float, default=20.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--sim-threshold", type=float, default=0.36)
    ap.add_argument("--max-variants", type=int, default=10)
    ap.add_argument("--out-prefix", default="bn")
    args = ap.parse_args()

    wav_path = ensure_wav(ROOT / "Munmun.mp3", ROOT / "work" / "munmun_16k_mono.wav")
    audio = load_audio(wav_path)
    total_sec = min(len(audio) / 16000.0, args.max_minutes * 60.0)
    audio = audio[:int(total_sec * 16000)]
    print(f"[audio] {total_sec:.1f}s @ 16 kHz loaded", flush=True)

    t0 = time.time()
    ear = EarONNX(HERE / "models" / "shobdo-ear-fc22-int8.onnx",
                  threads=args.threads, nbest_lm=True)
    echo = EchoONNX(HERE / "models" / "shobdo-echo-v1-int8.onnx", threads=args.threads)
    ref = dominant_speaker_ref(echo, audio)
    np.save(HERE / "models" / "munmun_ref.npy", ref)

    pieces = ear.pieces
    blank = int(ear.meta.get("blank_id", 0))
    all_words: list[dict] = []
    transcript_lines: list[str] = []
    step = args.chunk
    n_chunks = int(math.ceil(total_sec / step))
    for ci in range(n_chunks):
        offset = ci * step
        seg = audio[int(offset * 16000):int(min(total_sec, offset + step) * 16000)]
        if len(seg) < 16000:
            break
        lp = _ear_log_probs_fast(ear, seg)
        if len(lp) == 0:
            continue
        ids = np.argmax(lp, axis=1).tolist()
        collapsed: list[int] = []
        prev = blank
        for tid in ids:
            if tid != blank and tid != prev and 0 <= tid < len(pieces):
                collapsed.append(tid)
            prev = tid
        pairs = ctc_viterbi(lp, collapsed, blank)
        words = pieces_to_words(pairs, pieces, offset, offset + len(seg) / 16000.0)
        # improved beam+LM phrase transcript
        line = ear.decode_log_probs(lp.tolist(), nbest_lm=True) if ci % 1 == 0 else ""
        if isinstance(line, dict):
            line = line.get("text", "")
        transcript_lines.append(f"[{int(offset // 60):02d}:{int(offset % 60):02d}] {line}")
        # Echo score every word using 1.6 s context around the word
        for w in words:
            dur = w["end"] - w["start"]
            if dur < 0.10 or dur > 1.60:
                continue
            s = max(0.0, w["start"] - 0.6)
            e = min(total_sec, w["end"] + 0.6)
            ctx = audio[int(s * 16000):int(e * 16000)]
            if len(ctx) < 16000:
                continue
            emb = np.asarray(echo.embed_audio(ctx, sample_rate=16000), dtype=np.float32)
            w["sim"] = round(float(cosine_similarity_py(ref, emb)), 3)
            all_words.append(w)
        if ci % 10 == 0 or ci == n_chunks - 1:
            print(f"[asr] chunk {ci + 1}/{n_chunks} t={offset:.0f}s words={len(all_words)} "
                  f"elapsed={time.time() - t0:.0f}s", flush=True)

    (HERE / "transcript_bn.txt").write_text("\n".join(transcript_lines) + "\n", encoding="utf-8")
    with open(HERE / "words_raw_bn.json", "w", encoding="utf-8") as f:
        json.dump(all_words, f, ensure_ascii=False)
    print(f"[asr] done: {len(all_words)} timed words in {time.time() - t0:.0f}s", flush=True)

    # ---- build unit-selection corpus ----
    hp_sos = butter(4, 70.0, btype="high", fs=16000, output="sos")
    by_word: dict[str, list[dict]] = {}
    sims = []
    for w in all_words:
        txt = w["text"]
        if not BENGALI_RE.search(txt) or len(txt) > 28:
            continue
        sims.append(w["sim"])
        if w["sim"] < args.sim_threshold:
            continue
        by_word.setdefault(nfc(txt), []).append(w)

    if sims:
        arr = np.asarray(sims)
        print(f"[speaker] word sim percentiles p10={np.percentile(arr,10):.3f} "
              f"p50={np.percentile(arr,50):.3f} p90={np.percentile(arr,90):.3f}", flush=True)

    # pick best variants per word: score high speaker sim, natural duration, prefer clean energy
    selected: list[tuple[str, dict]] = []
    for word, cands in by_word.items():
        def score(w):
            d = w["end"] - w["start"]
            dur_pen = abs(d - 0.35)
            return w["sim"] * 2.0 - dur_pen - (0.15 if d < 0.16 else 0.0)
        cands.sort(key=score, reverse=True)
        for w in cands[:args.max_variants]:
            selected.append((word, w))
    selected.sort(key=lambda t: (t[1]["start"], t[1]["end"]))

    corpus_chunks: list[np.ndarray] = []
    index: dict[str, list[dict]] = {}
    cursor = 0
    pad = int(0.035 * 16000)
    for word, w in selected:
        s0 = int(max(0.0, w["start"] - 0.015) * 16000)
        s1 = int(min(total_sec, w["end"] + 0.025) * 16000)
        unit = audio[s0:s1].copy()
        if len(unit) < int(0.10 * 16000):
            continue
        unit = denoise_unit(unit, hp_sos)
        corpus_chunks.append(np.zeros(pad, dtype=np.float32))
        body_start = cursor + pad
        corpus_chunks.append(unit)
        cursor = body_start + len(unit) + pad
        index.setdefault(word, []).append({
            "start": round(body_start / 16000.0, 4),
            "dur": round(len(unit) / 16000.0, 4),
            "sim": w["sim"],
            "t": w["start"],
        })

    corpus = np.concatenate(corpus_chunks).astype(np.float32)
    peak = float(np.max(np.abs(corpus)) + 1e-9)
    corpus *= (10 ** (-3.0 / 20.0)) / peak
    wav_out = ROOT / "work" / "corpus_bn.wav"
    opus_out = HERE / "corpus_bn.opus"
    wavfile.write(wav_out, 16000, (corpus * 32767).clip(-32768, 32767).astype(np.int16))
    encode_opus(wav_out, opus_out)

    meta = {
        "language": "bn",
        "sample_rate": 16000,
        "source": "Munmun.mp3 (6-oKkjDnn2o)",
        "source_seconds": round(total_sec, 2),
        "speaker_threshold": args.sim_threshold,
        "corpus_file": "corpus_bn.opus",
        "corpus_seconds": round(len(corpus) / 16000.0, 2),
        "unique_words": len(index),
        "total_units": sum(len(v) for v in index.values()),
        "words": index,
    }
    (HERE / f"index_{args.out_prefix}.json").write_text(
        json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"[done] {meta['unique_words']} unique Bengali words, {meta['total_units']} units, "
          f"corpus {meta['corpus_seconds']:.1f}s ({opus_out.stat().st_size / 1e6:.1f} MB), "
          f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
