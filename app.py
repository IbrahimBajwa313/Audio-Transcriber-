"""Local meeting transcriber: faster-whisper on the GPU, Gradio UI at http://127.0.0.1:7860"""
import json, os, sys, threading, time, urllib.error, urllib.request, wave
from datetime import datetime
from pathlib import Path

# Started with the system Python (VS Code Run button, plain `python app.py`)? Re-run inside .venv.
_venv = Path(__file__).parent / ".venv"
if __name__ == "__main__" and Path(sys.prefix).resolve() != _venv.resolve():
    import subprocess
    sys.exit(subprocess.call([str(_venv / "Scripts" / "python.exe"), __file__, *sys.argv[1:]]))

# Windows: make the pip-installed CUDA DLLs (cuBLAS, cuDNN) findable by CTranslate2.
for pkg in ("cublas", "cudnn"):
    d = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia" / pkg / "bin"
    if d.is_dir():
        os.add_dll_directory(str(d))
        os.environ["PATH"] = str(d) + os.pathsep + os.environ["PATH"]

import numpy as np
import gradio as gr
from faster_whisper import WhisperModel
from faster_whisper.utils import download_model

ROOT = Path(__file__).parent
REC_DIR, OUT_DIR = ROOT / "recordings", ROOT / "transcripts"
REC_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)
MODEL_NAME = os.environ.get("WHISPER_MODEL", "large-v3")  # ~3 GB in 8 GB VRAM; turbo is much worse on Urdu
SR = 16000
# Steers spelling/script: Urdu meetings mix in English words, which should come out in Urdu script.
PROMPTS = {"ur": "یہ ایک کاروباری میٹنگ ہے جس میں اردو کے ساتھ انگریزی الفاظ بھی استعمال ہوتے ہیں، جیسے "
                 "کلائنٹ، ڈیولپمنٹ، ریونیو، پروفائل، ایگریمنٹ، فیس اور پارٹنرشپ۔"}

# Meeting notes come from a local LLM served by Ollama (https://ollama.com).
OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
NOTES_MODEL = os.environ.get("NOTES_MODEL", "gemma4:e4b")
NOTES_PROMPT = """You turn raw meeting transcripts into clear meeting notes.
The transcript is machine-generated (often Urdu with English words mixed in) and contains recognition errors: infer the intended meaning, but never invent facts, names or numbers that are not there.
Write the notes in English, in Markdown, with these sections:
## Summary  (3-5 sentences)
## Key points
## Decisions
## Action items  (- [ ] task — owner, if one is named)
## Numbers & figures  (prices, fees, dates, durations mentioned)
## Open questions
Lines may start with a speaker name ("Name: ..."): use the names to say who said, decided or owns what.
Leave a section out if the meeting has nothing for it. Be concise."""

_model = None
def get_model():
    global _model
    if _model is None:
        # Public model: never send a saved (possibly expired) HF token.
        path = download_model(MODEL_NAME, cache_dir=str(ROOT / "models"), use_auth_token=False)
        try:
            _model = WhisperModel(path, device="cuda", compute_type="float16")
        except Exception as e:
            print(f"GPU load failed ({e}); falling back to CPU", flush=True)
            _model = WhisperModel(path, device="cpu", compute_type="int8")
    return _model

def ts(sec):
    s = int(sec)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"

def channels(path):
    """Our recordings are stereo (left = your mic, right = call audio): return them, else None."""
    try:
        with wave.open(path) as w:
            if w.getnchannels() == 2 and w.getsampwidth() == 2:
                return np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 2), w.getframerate()
    except (wave.Error, EOFError, OSError):
        pass
    return None

def speaker(chans, seg, me, others):
    """Whoever's channel is louder during the segment spoke it: Meet/Zoom never play your own voice back."""
    a, sr = chans
    x = a[int(seg.start * sr):int(seg.end * sr)].astype(np.float32)
    if not len(x):
        return others
    mic, call = np.sqrt((x ** 2).mean(axis=0))
    return me if mic > call else others

def transcribe(path, language, me="", others=""):
    """Generator: yields (text so far, saved .txt path or None, status line)."""
    if not path:
        yield "", None, "⚠️ Choose an audio file first."
        return
    t0 = time.time()
    yield "", None, "⏳ Reading audio…"
    segments, info = get_model().transcribe(
        path, language=None if language == "auto" else language,
        beam_size=5, vad_filter=True, vad_parameters={"min_silence_duration_ms": 500},
        condition_on_previous_text=False,  # stops one bad line repeating for minutes
        initial_prompt=PROMPTS.get(language))
    head = f"Language: {info.language} ({info.language_probability:.0%}) | Duration: {ts(info.duration)}\n\n"
    lines = []
    chans = channels(path)
    for seg in segments:
        who = f"{speaker(chans, seg, me or 'Me', others or 'Others')}: " if chans else ""
        lines.append(f"[{ts(seg.start)}] {who}{seg.text.strip()}")
        pct = min(100, int(seg.end / max(info.duration, 1) * 100))
        yield head + "\n".join(lines), None, f"⏳ Transcribing… {ts(seg.end)} / {ts(info.duration)} ({pct}%)"
    out = OUT_DIR / f"{Path(path).stem}_{datetime.now():%Y%m%d_%H%M%S}.txt"
    out.write_text(head + "\n".join(lines), encoding="utf-8")
    yield head + "\n".join(lines), str(out), f"✅ Done in {ts(time.time() - t0)} · saved to transcripts\\{out.name}"

def make_notes(transcript):
    """Generator: yields (notes so far, saved .md path or None)."""
    if not transcript.strip():
        yield "⚠️ Transcribe something first.", None
        return
    yield f"⏳ Writing notes with {NOTES_MODEL}…", None
    body = json.dumps({"model": NOTES_MODEL, "stream": True, "think": False, "keep_alive": 0,  # free VRAM for Whisper
                       "options": {"num_ctx": 32768, "temperature": 0.2},  # 32k tokens ≈ 1 hour of Urdu speech
                       "messages": [{"role": "system", "content": NOTES_PROMPT},
                                    {"role": "user", "content": transcript}]}).encode()
    try:
        resp = urllib.request.urlopen(urllib.request.Request(f"{OLLAMA}/api/chat", body), timeout=600)
    except urllib.error.HTTPError as e:
        yield f"❌ Ollama error: {e.read().decode(errors='replace')} (is `{NOTES_MODEL}` pulled?)", None
        return
    except OSError as e:
        yield f"❌ Can't reach Ollama at {OLLAMA} ({e}). Start Ollama and try again.", None
        return
    notes = ""
    with resp:
        for line in resp:
            notes += json.loads(line).get("message", {}).get("content", "")
            yield notes, None
    out = OUT_DIR / f"notes_{datetime.now():%Y%m%d_%H%M%S}.md"
    out.write_text(notes, encoding="utf-8")
    yield notes, str(out)

# ---------- Meeting recorder: microphone + system audio (what other participants say) ----------
class Recorder:
    def __init__(self):
        self.thread, self.stop_flag, self.path, self.error = None, threading.Event(), None, None

    def start(self):
        if self.thread and self.thread.is_alive():
            return "Already recording."
        self.stop_flag.clear()
        self.error = None
        self.started = time.time()
        self.path = REC_DIR / f"meeting_{datetime.now():%Y%m%d_%H%M%S}.wav"
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        time.sleep(0.5)
        return f"❌ {self.error}" if self.error else "🔴 Recording · 00:00:00"

    def _run(self):
        import ctypes, soundcard as sc
        # soundcard only initialises COM in the thread that first imports it; every new recording thread needs its own.
        ctypes.windll.ole32.CoInitializeEx(None, 0)
        try:
            mic = sc.default_microphone()
            loop = sc.get_microphone(sc.default_speaker().name, include_loopback=True)
            # Written to disk chunk by chunk so a crash never loses the meeting.
            with wave.open(str(self.path), "wb") as wf, \
                 mic.recorder(samplerate=SR, channels=1) as m, loop.recorder(samplerate=SR, channels=1) as l:
                wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR)
                n = SR // 10
                while not self.stop_flag.is_set():
                    a, b = m.record(numframes=n)[:, 0], l.record(numframes=n)[:, 0]
                    k = min(len(a), len(b))
                    # Stereo, not mixed: left = mic, right = call audio, so each line can be labelled with who spoke.
                    lr = np.clip(np.stack([a[:k], b[:k]], axis=1), -1, 1)
                    wf.writeframes((lr * 32767).astype(np.int16).tobytes())
        except Exception as e:
            self.error = repr(e)
            print("Recorder error:", self.error, flush=True)

    def stop(self):
        if not (self.thread and self.thread.is_alive()):
            return None
        self.stop_flag.set()
        self.thread.join()
        return str(self.path)

rec = Recorder()

def start_recording():
    msg = rec.start()
    rec_ok = not msg.startswith("❌")
    return msg, gr.Button(interactive=not rec_ok), gr.Button(interactive=rec_ok)

def recording_tick():
    if rec.thread and rec.thread.is_alive() and not rec.stop_flag.is_set():
        return f"🔴 Recording · {ts(time.time() - rec.started)}"
    return gr.skip()

def stop_and_transcribe(language, me, others):
    path = rec.stop()
    idle = gr.Button(interactive=True), gr.Button(interactive=False)
    if not path:
        yield "", None, None, "Not recording.", *idle
        return
    for text, f, status in transcribe(path, language, me, others):
        yield text, f, path, status, *idle

LANGS = [("Urdu", "ur"), ("English", "en"), ("Auto-detect", "auto"), ("Hindi", "hi"), ("Arabic", "ar"),
         ("Punjabi", "pa"), ("Spanish", "es"), ("French", "fr"), ("German", "de"), ("Turkish", "tr"),
         ("Chinese", "zh"), ("Japanese", "ja"), ("Russian", "ru"), ("Portuguese", "pt"), ("Italian", "it")]

THEME = gr.themes.Base(primary_hue="violet", secondary_hue="indigo", neutral_hue="zinc", radius_size="md",
                       font=[gr.themes.GoogleFont("Inter"), "Segoe UI", "system-ui", "sans-serif"],
                       font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "Cascadia Mono", "Consolas", "monospace"]
).set(
    body_background_fill_dark="#08080b", background_fill_primary_dark="#0f0f13", background_fill_secondary_dark="#0b0b0f",
    block_background_fill_dark="#111116", block_border_color_dark="#22222a", block_border_width="1px",
    block_label_background_fill_dark="transparent", block_label_text_color_dark="#8b8b98", block_label_border_width="0px",
    block_title_text_color_dark="#8b8b98", border_color_primary_dark="#26262f",
    input_background_fill_dark="#0a0a0e", input_border_color_dark="#26262f", input_border_color_focus_dark="#7c5cff",
    button_primary_background_fill_dark="linear-gradient(135deg,#6d5dfc 0%,#9b5cff 100%)",
    button_primary_background_fill_hover_dark="linear-gradient(135deg,#7b6dff 0%,#a970ff 100%)",
    button_primary_text_color_dark="#ffffff", button_primary_border_color_dark="transparent",
    button_secondary_background_fill_dark="#17171d", button_secondary_background_fill_hover_dark="#1e1e26",
    button_secondary_border_color_dark="#2a2a34", button_secondary_text_color_dark="#d4d4dc",
    button_cancel_background_fill_dark="#2a1215", button_cancel_background_fill_hover_dark="#3a161b",
    button_cancel_border_color_dark="#5c1d24", button_cancel_text_color_dark="#ff6b7a",
    shadow_drop="none", shadow_drop_lg="none",
)

CSS = """
.gradio-container { max-width: 1480px !important; margin: 0 auto !important; padding: 20px 28px !important; }
footer { display: none !important; }

/* top bar */
#topbar { align-items: center !important; border-bottom: 1px solid #1c1c23; padding-bottom: 18px; margin-bottom: 6px; }
.brand { display: flex; align-items: center; gap: 14px; }
.logo { width: 44px; height: 44px; border-radius: 12px; display: grid; place-items: center;
        background: linear-gradient(135deg,#6d5dfc,#b05cff); box-shadow: 0 0 0 1px #ffffff1a inset, 0 8px 30px -8px #8b5cf6aa; }
.brand-title { font-size: 20px; font-weight: 650; letter-spacing: -.01em; color: #f4f4f6; line-height: 1.1; }
.brand-sub { font-size: 12.5px; color: #7d7d8a; margin-top: 3px; }
.pills { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }
.pill { display: inline-flex; align-items: center; gap: 7px; font: 500 11.5px/1 'JetBrains Mono', Consolas, monospace;
        color: #b4b4c0; background: #121218; border: 1px solid #24242d; padding: 6px 10px; border-radius: 999px; }
.dot { width: 7px; height: 7px; border-radius: 50%; background: #22c55e; box-shadow: 0 0 8px #22c55e; }
.dot.warn { background: #f59e0b; box-shadow: 0 0 8px #f59e0b; }
#lang { background: transparent !important; border: 0 !important; }

/* tabs as segmented control */
.tab-wrapper, div[role="tablist"] { border: 0 !important; }
button[role="tab"] { border: 1px solid transparent !important; border-radius: 8px !important; padding: 8px 16px !important;
                     color: #8b8b98 !important; font-weight: 550 !important; margin-right: 4px; }
button[role="tab"][aria-selected="true"] { background: #16161d !important; border-color: #2a2a34 !important; color: #f4f4f6 !important; }
button[role="tab"][aria-selected="true"]::after { display: none !important; }

/* panels */
.panel { background: #0e0e12; border: 1px solid #1f1f27; border-radius: 14px; padding: 16px !important; gap: 12px !important; }
.section { font: 600 11px/1 'JetBrains Mono', Consolas, monospace; letter-spacing: .12em; text-transform: uppercase; color: #6b6b78; }
.section p { margin: 0 !important; }
.hint { color: #8b8b98; font-size: 13px; }
.steps ol { margin: 6px 0 0 0; padding-left: 18px; color: #b4b4c0; font-size: 13.5px; line-height: 1.8; }

/* status line */
.status { min-height: 40px; padding: 10px 14px !important; border-radius: 10px; background: #0a0a0e; border: 1px solid #1f1f27;
          font: 500 13px/1.5 'JetBrains Mono', Consolas, monospace; color: #c8c8d2; }
.status p { margin: 0 !important; }

/* transcript */
.transcript textarea { font-family: 'JetBrains Mono', 'Cascadia Mono', Consolas, monospace !important; font-size: 13.5px !important;
                       line-height: 1.75 !important; color: #d6d6de !important; background: #08080b !important;
                       border: 1px solid #1f1f27 !important; padding: 16px 18px !important; }
.transcript textarea::placeholder { color: #4b4b56 !important; }
.transcript span[data-testid="block-info"], .section-label { font: 600 11px/1 'JetBrains Mono', Consolas, monospace !important;
              letter-spacing: .12em; text-transform: uppercase; color: #6b6b78 !important; }
button.lg { height: 46px; font-weight: 600 !important; letter-spacing: .01em; }
"""

def header_html():
    gpu = _model is not None and _model.model.device == "cuda"
    device = "GPU · CUDA FP16" if gpu else "CPU · INT8"
    return f"""<div class="brand">
  <div class="logo"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round">
    <path d="M3 12v0M7 8v8M11 4v16M15 7v10M19 10v4M21 12v0"/></svg></div>
  <div><div class="brand-title">Local Transcriber</div><div class="brand-sub">On-device speech-to-text workstation</div></div>
</div>
<div class="pills">
  <span class="pill"><span class="dot{'' if gpu else ' warn'}"></span>{device}</span>
  <span class="pill">model · {MODEL_NAME}</span>
  <span class="pill">VAD · beam 5</span>
  <span class="pill">🔒 100% offline</span>
</div>"""

def notes_block(transcript):
    """Notes button + output under a transcript box, wired to it."""
    with gr.Row():
        btn = gr.Button(f"📝  Make meeting notes  ·  {NOTES_MODEL}", variant="secondary")
        dl = gr.DownloadButton("⬇  Download notes (.md)", variant="secondary")
    notes = gr.Markdown(elem_classes="status")
    btn.click(make_notes, transcript, [notes, dl])

def section(text):
    return gr.Markdown(text, elem_classes="section")

def transcript_box():
    return gr.Textbox(label="Transcript", lines=24, max_lines=24, buttons=["copy"], autoscroll=True,
                      elem_classes="transcript", placeholder="Waiting for audio…  segments stream in here with timestamps.")

with gr.Blocks(title="Local Transcriber", fill_width=True) as demo:
    with gr.Row(elem_id="topbar"):
        gr.HTML(header_html, scale=4)  # callable: re-rendered on page load, after the model has picked its device
        lang = gr.Dropdown(LANGS, value="ur",  # auto-detect often hears Urdu as Hindi
                            label="Source language", scale=0, min_width=220, elem_id="lang")
        me = gr.Textbox("Ibrahim", label="Your name", scale=0, min_width=160)
        others = gr.Textbox("Others", label="Other side's name(s)", scale=0, min_width=200,
                            placeholder="e.g. Muzammil, or Client team")

    with gr.Tab("Upload file"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=2, elem_classes="panel"):
                section("01 · Input")
                f_in = gr.Audio(type="filepath", sources=["upload", "microphone"], label="mp3 · wav · m4a · mp4 · …",
                                show_label=True)
                f_btn = gr.Button("▶  Transcribe", variant="primary", size="lg")
                section("02 · Export")
                f_file = gr.DownloadButton("⬇  Download transcript (.txt)", variant="secondary")
            with gr.Column(scale=3, elem_classes="panel"):
                section("Output")
                f_status = gr.Markdown("Idle · ready", elem_classes="status")
                f_out = transcript_box()
                notes_block(f_out)
        f_btn.click(transcribe, [f_in, lang, me, others], [f_out, f_file, f_status])

    with gr.Tab("Record meeting"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=2, elem_classes="panel"):
                section("01 · Capture")
                gr.Markdown("Records **microphone + system audio** together, so everyone on Zoom, Meet or Teams is "
                            "captured.\n\n1. Press **Start** before the call\n2. Press **Stop & transcribe** when it ends\n"
                            "3. Audio is written to disk live, so nothing is lost if the app closes\n\n"
                            "Each line is labelled with **your name** (your mic) or the **other side's name** (call audio), "
                            "set at the top.",
                            elem_classes=["hint", "steps"])
                with gr.Row():
                    r_start = gr.Button("●  Start recording", variant="primary", size="lg")
                    r_stop = gr.Button("■  Stop & transcribe", variant="stop", size="lg", interactive=False)
                section("02 · Export")
                r_wav = gr.DownloadButton("⬇  Download recording (.wav)", variant="secondary")
                r_file = gr.DownloadButton("⬇  Download transcript (.txt)", variant="secondary")
            with gr.Column(scale=3, elem_classes="panel"):
                section("Output")
                r_status = gr.Markdown("Idle · not recording", elem_classes="status")
                r_out = transcript_box()
                notes_block(r_out)
        r_start.click(start_recording, None, [r_status, r_start, r_stop])
        r_stop.click(stop_and_transcribe, [lang, me, others], [r_out, r_file, r_wav, r_status, r_start, r_stop])
        gr.Timer(1).tick(recording_tick, None, r_status, show_progress="hidden")

if __name__ == "__main__":
    print("Loading model (first run downloads it)...", flush=True)
    get_model()
    demo.queue().launch(server_name="127.0.0.1", inbrowser=True, theme=THEME, css=CSS,
                        js="() => document.body.classList.add('dark')")  # always dark
