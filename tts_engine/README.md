# মুনমুন ভয়েস — Offline Bengali TTS from Dr. Munmun Jahan's lecture

A **100% offline Bengali text-to-speech** system built from `Munmun.mp3`
(the 81-minute lecture *"মেয়েদের মন আসলে কী চায়? | PMS, Mood Swings, Marriage, & Women's Psychology — Dr. Munmun Jahan"*,
YouTube `6-oKkjDnn2o`). No API keys, no cloud calls, no external TTS service.

## What it does

| Mode | How it works | Voice |
|---|---|---|
| `auto` (default) | Word-level unit selection from Dr. Munmun's own denoised 81-minute voice bank; any word missing from the bank is spoken by an offline Bengali neural voice, loudness-matched and crossfaded in | Dr. Munmun + Bangladeshi female neural fallback |
| `munmun` | Concatenation only — strictly her recorded words; unknown words skipped | 100% Dr. Munmun |
| `neural` | Fluent end-to-end Bengali neural TTS (4 voices: `bd_female`, `bd_male`, `in_female`, `in_male`) | Shobdo Voice v2 Pro |

### Voice bank construction (`build_voicebank.py`)
1. **Bengali ASR** — Shobdo Ear FC22 (streaming CTC, 7.7% CER) transcribes the entire
   lecture in 20-second chunks, yielding per-frame CTC log-probabilities.
2. **Word-level forced alignment** — monotonic CTC Viterbi alignment maps recognised
   pieces to 80 ms frames, giving start/end times for every spoken word (~6,500 words).
3. **Speaker filtering** — Shobdo Echo (192-d speaker embedding) clusters the lecture
   into speakers and keeps only units matching the dominant speaker (Dr. Munmun),
   excluding the podcast host.
4. **Cleaning & packing** — 70 Hz high-pass + stationary spectral noise gate +
   loudness matching; units packed into a 9.4 MB Opus corpus with `index_bn.json`
   (4,584 unique Bengali words, 5,909 units, 43.8 min of cleaned speech).

### Neural fallback (`neural_voice.py`)
Shobdo Voice v2 Pro INT8 ONNX (4.64M params, 9.5 MB, 5.0% phoneme error rate,
24 kHz, Apache-2.0) + full Bengali text normalisation. Runs on CPU in ~0.5–1 s.

## Quick start

```bash
pip install -r tts_engine/requirements.txt
python3 tts_engine/setup_models.py            # fetches 36 MB of Apache-2.0 ONNX models

# Web UI (recommended) — listens on 0.0.0.0:8765
python3 tts_engine/web_app.py

# CLI
python3 tts_engine/munmun_voice.py say "মেয়েরা কেন সবাইকে খুশি রাখতে চায়?" --mode auto
python3 tts_engine/munmun_voice.py say "আজকের আলোচনা: মন ও হরমোন।" --mode neural --voice bd_female
python3 tts_engine/munmun_voice.py stats
```

HTTP API: `GET /api/stats`, `POST /api/speak` with
`{"text": "...", "mode": "auto", "voice": "bd_female", "speed": 1.0}`
→ returns `audio/wav` plus an `X-Info` JSON header with coverage statistics.

## Rebuild the voice bank from `Munmun.mp3`

```bash
python3 tts_engine/build_voicebank.py --threads 4
```
Takes ~8 minutes on CPU; regenerates `index_bn.json`, `corpus_bn.opus`,
`transcript_bn.txt` and `words_raw_bn.json`.

## Files

- `build_voicebank.py` — ASR + CTC alignment + speaker filter + corpus builder
- `munmun_voice.py` — unit-selection / hybrid / neural synthesis + CLI
- `neural_voice.py` — Shobdo Voice ONNX wrapper
- `web_app.py` — stdlib web UI + WAV API
- `denoise.py` — standalone weight-free offline audio denoiser
- `setup_models.py` — pinned codeload.github.com model downloader
- `vendor/` — vendored Apache-2.0 Shobdo Python runtime (`shobdo`, `shobdo_voice`, `shobdo_ear`, `shobdo_echo`, …)
- `models/` — ONNX weights (gitignored; created by `setup_models.py`)
- `index_bn.json`, `corpus_bn.opus` — generated Bengali voice bank
- `index_en.json`, `corpus.opus` — earlier English prototype bank (used for English words)
- `transcript_bn.txt` — full 81-minute Bengali ASR transcript with timestamps

## Honest limitations

- This is **not** neural voice cloning: `auto`/`munmun` modes splice Dr. Munmun's
  real recorded word units, so intonation is word-by-word rather than full-sentence
  prosody. For completely fluent Bengali, use `neural` mode.
- Because the source is an unscripted, noisy podcast recording, the ASR-derived
  lexicon contains some misrecognised word labels; exact matches are used verbatim
  (no unsafe fuzzy substitution) and all other words go to the neural voice.
- `neural` mode uses a Bangladeshi female voice (not Dr. Munmun's identity).

## Credits & licences

- Shobdo (Voice v2 Pro, Ear FC22, Echo v1) — `github.com/muhib-karim/shobdo`, Apache-2.0 (vendored runtime + LICENSE)
- Source lecture audio — Dr. Munmun Jahan / Simra Khan Podcast
- `denoise.py` uses `noisereduce` (MIT) + scipy; `imageio-ffmpeg` supplies ffmpeg.
