#!/usr/bin/env python3
"""Local web UI + JSON/WAV API for Munmun Voice (stdlib only, zero web deps).

Run:  python3 tts_engine/web_app.py [--port 8765]
Then open http://localhost:8765 (or the Arena live preview URL).
"""
from __future__ import annotations

import argparse
import io
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from munmun_voice import MunmunVoice, SR

HERE = Path(__file__).resolve().parent
_engine: MunmunVoice | None = None
_lock = threading.Lock()

SAMPLES = [
    "আসসালামু আলাইকুম, আজ আমরা মেয়েদের মন আসলে কী চায় তা নিয়ে কথা বলব।",
    "মেয়েরা কেন সবাইকে খুশি রাখতে চায়?",
    "পিএমএস মানে প্রিমেনস্ট্রুয়াল সিন্ড্রোম। হরমোনের পরিবর্তনের কারণে মুড সুইংস হয়।",
    "নিজেকে ভালোবাসা খুবই জরুরি। প্রতিটি মেয়ের নিজের মতো অনুভূতি আছে।",
    "আজকে বৃষ্টি হচ্ছে, আমি চা খেতে যাব।",
]

HTML = """<!doctype html>
<html lang="bn">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>মুনমুন ভয়েস — অফলাইন বাংলা TTS</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --line:#2a3340; --fg:#e8eef5; --mut:#93a4b8; --acc:#e8a87c; --acc2:#7cc4b0; }
  * { box-sizing:border-box }
  body { margin:0; background:radial-gradient(1000px 600px at 20% -10%, #203040 0%, var(--bg) 60%);
         color:var(--fg); font-family:"Noto Sans Bengali","Hind Siliguri",system-ui,-apple-system,sans-serif; min-height:100vh; }
  .wrap { max-width:840px; margin:0 auto; padding:40px 20px 60px }
  h1 { font-size:30px; margin:0 0 6px; letter-spacing:-.3px }
  h1 span { color:var(--acc) }
  .sub { color:var(--mut); font-size:14px; margin:0 0 26px; line-height:1.6 }
  .card { background:var(--card); border:1px solid var(--line); border-radius:16px; padding:24px; box-shadow:0 12px 40px #0004 }
  label { display:block; font-size:13px; color:var(--mut); margin:14px 0 6px }
  textarea { width:100%; min-height:130px; background:#0e131a; color:var(--fg); border:1px solid var(--line);
             border-radius:12px; padding:14px 16px; font:inherit; font-size:17px; line-height:1.7; resize:vertical }
  textarea:focus { outline:none; border-color:var(--acc) }
  .row { display:flex; flex-wrap:wrap; gap:14px; align-items:center; margin-top:14px }
  select, input[type=range] { background:#0e131a; color:var(--fg); border:1px solid var(--line); border-radius:10px;
             padding:9px 12px; font:inherit; font-size:14px }
  .field { display:flex; flex-direction:column; gap:5px; flex:1 1 160px }
  .field small { color:var(--mut); font-size:11px }
  button { background:var(--acc); color:#1b120c; border:0; border-radius:12px; padding:13px 26px;
           font:inherit; font-weight:700; font-size:16px; cursor:pointer; transition:.15s }
  button:hover { filter:brightness(1.08) } button:disabled { opacity:.6; cursor:wait }
  .chips { display:flex; flex-wrap:wrap; gap:8px; margin-top:16px }
  .chip { background:#1e2733; border:1px solid var(--line); color:var(--fg); border-radius:99px;
          padding:7px 13px; font-size:12.5px; cursor:pointer; font-family:inherit }
  .chip:hover { border-color:var(--acc) }
  .out { margin-top:22px; padding:16px; background:#0e131a; border:1px solid var(--line); border-radius:12px; display:none }
  .out.show { display:block }
  audio { width:100%; margin-top:8px }
  .meta { color:var(--mut); font-size:12.5px; margin-top:10px; display:flex; gap:14px; flex-wrap:wrap }
  .badge { display:inline-block; background:#203030; color:var(--acc2); border-radius:6px; padding:2px 8px; font-size:12px }
  .dl { color:var(--acc); text-decoration:none; font-size:13px }
  .stats { margin-top:22px; color:var(--mut); font-size:12px; display:flex; gap:18px; flex-wrap:wrap }
  .err { color:#ff9b9b; font-size:13px; margin-top:10px }
</style>
</head>
<body>
<div class="wrap">
  <h1>মুনমুন <span>ভয়েস</span></h1>
  <p class="sub">সম্পূর্ণ অফলাইন বাংলা টেক্সট-টু-স্পিচ — ডা. মুনমুন জাহানের ৮১ মিনিটের রেকর্ডিং থেকে তৈরি কণ্ঠ ব্যাংক,
  সাথে প্রাকৃতিক বাংলা নিউরাল ভয়েসের সমর্থন। কোনো ইন্টারনেট বা API কী নেই।</p>
  <div class="card">
    <label for="txt">বাংলা লেখা লিখুন</label>
    <textarea id="txt" placeholder="এখানে বাংলায় লিখুন..."></textarea>
    <div class="chips" id="samples"></div>
    <div class="row">
      <div class="field"><label>মোড / Mode</label>
        <select id="mode">
          <option value="auto">হাইব্রিড (মুনমুন + নিউরাল ফলব্যাক)</option>
          <option value="neural">নিউরাল (সাবলীল বাংলা)</option>
          <option value="munmun">শুধু মুনমুনের রেকর্ড করা শব্দ</option>
        </select>
      </div>
      <div class="field"><label>নিউরাল কণ্ঠ</label>
        <select id="voice">
          <option value="bd_female">বাংলাদেশী নারী (bd_female)</option>
          <option value="bd_male">বাংলাদেশী পুরুষ (bd_male)</option>
          <option value="in_female">ভারতীয় নারী (in_female)</option>
          <option value="in_male">ভারতীয় পুরুষ (in_male)</option>
        </select>
      </div>
      <div class="field"><label>গতি: <span id="spdv">১.০×</span></label>
        <input id="speed" type="range" min="0.7" max="1.4" step="0.05" value="1.0">
      </div>
    </div>
    <div class="row" style="margin-top:18px">
      <button id="go">▶ শুনুন / Speak</button>
      <div class="meta" id="cov"></div>
    </div>
    <div class="err" id="err"></div>
    <div class="out" id="out">
      <audio id="player" controls></audio>
      <div class="meta">
        <span class="badge" id="badge"></span>
        <span id="info"></span>
        <a class="dl" id="dl" download="munmun_voice.wav">↓ WAV ডাউনলোড</a>
      </div>
    </div>
  </div>
  <div class="stats" id="stats"></div>
</div>
<script>
const $ = id => document.getElementById(id);
$('samples').innerHTML = SAMPLES_PLACEHOLDER.map((s,i)=>
  `<button class="chip" onclick="document.getElementById('txt').value=this.textContent">${s}</button>`).join('');
$('speed').oninput = e => $('spdv').textContent = parseFloat(e.target.value).toFixed(2)+'×';
fetch('/api/stats').then(r=>r.json()).then(s=>{
  $('stats').innerHTML = `<span>📚 ${s.unique_bengali_words.toLocaleString()} বাংলা শব্দ</span>
    <span>🎙 ${s.bengali_units.toLocaleString()} কণ্ঠ ইউনিট</span>
    <span>⏱ ${s.bengali_corpus_seconds} সেকেন্ড কণ্ঠ ব্যাংক</span>
    <span>📖 উৎস: ${s.source_minutes} মিনিট</span>`;
});
$('go').onclick = async () => {
  const btn=$('go'), err=$('err'), out=$('out');
  const text=$('txt').value.trim();
  if(!text){ err.textContent='কিছু লিখুন।'; return; }
  err.textContent=''; btn.disabled=true; btn.textContent='⏳ তৈরি হচ্ছে...';
  try {
    const r = await fetch('/api/speak', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({text, mode:$('mode').value, voice:$('voice').value,
                            speed:parseFloat($('speed').value)})});
    if(!r.ok) throw new Error(await r.text());
    const info = JSON.parse(r.headers.get('X-Info')||'{}');
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    $('player').src=url; $('dl').href=url; out.classList.add('show');
    $('badge').textContent = `${(info.coverage*100).toFixed(0)}% মুনমুনের কণ্ঠে`;
    $('info').textContent = `${info.seconds}s · ${info.units} ইউনিট · ${info.neural_runs} নিউরাল অংশ`;
    $('cov').textContent = `${info.in_voice_bank}/${info.total_words} শব্দ ভয়েস ব্যাংকে আছে`;
    $('player').play().catch(()=>{});
  } catch(e){ err.textContent='ত্রুটি: '+e.message; }
  finally { btn.disabled=false; btn.textContent='▶ শুনুন / Speak'; }
};
$('txt').addEventListener('keydown', e => { if((e.ctrlKey||e.metaKey)&&e.key==='Enter') $('go').click(); });
</script>
</body>
</html>"""


def get_engine() -> MunmunVoice:
    global _engine
    if _engine is None:
        _engine = MunmunVoice()
    return _engine


def wav_bytes(x: np.ndarray, sr: int = SR) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((x * 32767).clip(-32768, 32767).astype("<i2").tobytes())
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[web] {self.address_string()} {fmt % args}")

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        for k, v in (extra or {}).items():
            self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/api/stats"):
            self._send(200, json.dumps(get_engine().stats(), ensure_ascii=False).encode(),
                       "application/json")
        elif self.path in ("/", "/index.html"):
            page = HTML.replace("SAMPLES_PLACEHOLDER", json.dumps(SAMPLES, ensure_ascii=False))
            self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/api/speak":
            self._send(404, b"not found", "text/plain")
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n))
            text = str(req.get("text", "")).strip()
            mode = str(req.get("mode", "auto"))
            voice = str(req.get("voice", "bd_female"))
            speed = float(req.get("speed", 1.0))
            if not text or len(text) > 2000:
                raise ValueError("text must be 1-2000 chars")
            if mode not in ("auto", "munmun", "neural"):
                raise ValueError("invalid mode")
            with _lock:
                wav, info = get_engine().synthesize(text, mode=mode, voice=voice, speed=speed)
            self._send(200, wav_bytes(wav), "audio/wav",
                       {"X-Info": json.dumps(info, ensure_ascii=False)})
        except Exception as e:
            self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    print(f"[web] loading voice bank...", flush=True)
    get_engine()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[web] Munmun Voice UI at http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
