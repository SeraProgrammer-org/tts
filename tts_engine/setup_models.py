#!/usr/bin/env python3
"""Download the Apache-2.0 Shobdo ONNX models used by the Bengali TTS engine.

Models are fetched from a pinned commit of github.com/muhib-karim/shobdo via
codeload.github.com (a single ~36 MB zip), so no HuggingFace / release-asset
host is needed. The Python runtime is already vendored in `vendor/`.

Usage: python3 tts_engine/setup_models.py
"""
from __future__ import annotations

import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
PINNED_COMMIT = "ff2053550a2a7bec076d1b1bbbd3c4cf7135e020"
URL = f"https://codeload.github.com/muhib-karim/shobdo/zip/{PINNED_COMMIT}"
FILES = [
    "shobdo-voice-v2-pro-int8.onnx",
    "shobdo-voice-v2-pro-int8.json",
    "shobdo-ear-fc22-int8.onnx",
    "shobdo-ear-meta.json",
    "shobdo-ear-kn3-lm.json.gz",
    "shobdo-echo-v1-int8.onnx",
    "shobdo-echo-meta.json",
]


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    missing = [f for f in FILES if not (MODELS / f).exists()]
    if not missing:
        print(f"[setup] all {len(FILES)} model files present in {MODELS}")
        return
    print(f"[setup] fetching Shobdo models (commit {PINNED_COMMIT[:8]}) ...", flush=True)
    with urllib.request.urlopen(URL, timeout=600) as r:
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        prefix = next(n for n in z.namelist() if n.endswith("/web/models/"))
        for name in missing:
            src = prefix + name
            (MODELS / name).write_bytes(z.read(src))
            print(f"[setup] {name} ({(MODELS / name).stat().st_size / 1e6:.1f} MB)", flush=True)
    print("[setup] done")


if __name__ == "__main__":
    main()
