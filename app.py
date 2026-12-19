"""Local meeting transcriber: faster-whisper on the GPU, Gradio UI at http://127.0.0.1:7860"""
import os, sys, threading, time, wave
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
MODEL_NAME = os.environ.get("WHISPER_MODEL", "large-v3-turbo")  # ~1.6 GB, fits easily in 8 GB VRAM
SR = 16000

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

def transcribe(path, language):
    """Generator: yields (text so far, saved .txt path or None, status line)."""
    if not path:
        yield "", None, "⚠️ Choose an audio file first."
        return
    t0 = time.time()
    yield "", None, "⏳ Reading audio…"
    segments, info = get_model().transcribe(
        path, language=None if language == "auto" else language,
        beam_size=5, vad_filter=True, vad_parameters={"min_silence_duration_ms": 500})
    head = f"Language: {info.language} ({info.language_probability:.0%}) | Duration: {ts(info.duration)}\n\n"
    lines = []
    for seg in segments:
        lines.append(f"[{ts(seg.start)}] {seg.text.strip()}")
        pct = min(100, int(seg.end / max(info.duration, 1) * 100))
        yield head + "\n".join(lines), None, f"⏳ Transcribing… {ts(seg.end)} / {ts(info.duration)} ({pct}%)"
    out = OUT_DIR / f"{Path(path).stem}_{datetime.now():%Y%m%d_%H%M%S}.txt"
    out.write_text(head + "\n".join(lines), encoding="utf-8")
    yield head + "\n".join(lines), str(out), f"✅ Done in {ts(time.time() - t0)} · saved to transcripts\\{out.name}"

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
        import soundcard as sc
        try:
            mic = sc.default_microphone()
            loop = sc.get_microphone(sc.default_speaker().name, include_loopback=True)
            # Written to disk chunk by chunk so a crash never loses the meeting.
            with wave.open(str(self.path), "wb") as wf, \
                 mic.recorder(samplerate=SR, channels=1) as m, loop.recorder(samplerate=SR, channels=1) as l:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
                n = SR // 10
                while not self.stop_flag.is_set():
                    a, b = m.record(numframes=n)[:, 0], l.record(numframes=n)[:, 0]
                    k = min(len(a), len(b))
                    mix = np.clip(a[:k] + b[:k], -1, 1)
                    wf.writeframes((mix * 32767).astype(np.int16).tobytes())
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

def stop_and_transcribe(language):
    path = rec.stop()
    idle = gr.Button(interactive=True), gr.Button(interactive=False)
    if not path:
        yield "", None, None, "Not recording.", *idle
        return
    for text, f, status in transcribe(path, language):
        yield text, f, path, status, *idle

LANGS = [("Auto-detect", "auto"), ("English", "en"), ("Urdu", "ur"), ("Hindi", "hi"), ("Arabic", "ar"),
         ("Punjabi", "pa"), ("Spanish", "es"), ("French", "fr"), ("German", "de"), ("Turkish", "tr"),
         ("Chinese", "zh"), ("Japanese", "ja"), ("Russian", "ru"), ("Portuguese", "pt"), ("Italian", "it")]

THEME = gr.themes.Soft(primary_hue="indigo", secondary_hue="slate", radius_size="lg",
                       font=["Segoe UI", "system-ui", "sans-serif"], font_mono=["Cascadia Mono", "Consolas", "monospace"])
CSS = """
.gradio-container { max-width: 1200px !important; margin: auto; }
#header h1 { margin-bottom: 0; }
#header p { margin-top: 4px; opacity: .7; }
.status { font-size: 1.05em; min-height: 1.6em; }
textarea { font-family: 'Cascadia Mono', Consolas, monospace !important; font-size: 14px !important; line-height: 1.6 !important; }
"""

def transcript_box():
    return gr.Textbox(label="Transcript", lines=22, max_lines=22, buttons=["copy"], autoscroll=True,
                      placeholder="The transcript will appear here, line by line…")

with gr.Blocks(title="Local Transcriber", fill_width=True) as demo:
    with gr.Row(equal_height=True):
        gr.Markdown(f"# 🎙️ Local Transcriber\nRuns entirely on this computer · `{MODEL_NAME}` on your GPU",
                    elem_id="header")
        lang = gr.Dropdown(LANGS, value="auto", label="Language", scale=0, min_width=200)

    with gr.Tab("📁 Upload audio / video"):
        with gr.Row():
            with gr.Column(scale=2):
                f_in = gr.Audio(type="filepath", sources=["upload", "microphone"],
                                label="Audio or video file (mp3, wav, m4a, mp4…)")
                f_btn = gr.Button("Transcribe", variant="primary", size="lg")
                f_file = gr.File(label="Download transcript (.txt)", height=90)
            with gr.Column(scale=3):
                f_status = gr.Markdown(elem_classes="status")
                f_out = transcript_box()
        f_btn.click(transcribe, [f_in, lang], [f_out, f_file, f_status])

    with gr.Tab("🔴 Record meeting"):
        with gr.Row():
            with gr.Column(scale=2):
                gr.Markdown("Records your **microphone** and **system audio** (the other people on "
                            "Zoom, Meet or Teams) together.\n\n1. Press **Start** before the call.\n"
                            "2. Press **Stop & transcribe** when it ends.\n\n"
                            "The audio is saved as it records, so nothing is lost if the app closes.")
                with gr.Row():
                    r_start = gr.Button("● Start recording", variant="primary", size="lg")
                    r_stop = gr.Button("■ Stop & transcribe", variant="stop", size="lg", interactive=False)
                r_wav = gr.File(label="Recording (.wav)", height=90)
                r_file = gr.File(label="Download transcript (.txt)", height=90)
            with gr.Column(scale=3):
                r_status = gr.Markdown(elem_classes="status")
                r_out = transcript_box()
        r_start.click(start_recording, None, [r_status, r_start, r_stop])
        r_stop.click(stop_and_transcribe, lang, [r_out, r_file, r_wav, r_status, r_start, r_stop])
        gr.Timer(1).tick(recording_tick, None, r_status, show_progress="hidden")

if __name__ == "__main__":
    print("Loading model (first run downloads it)...", flush=True)
    get_model()
    demo.queue().launch(server_name="127.0.0.1", inbrowser=True, theme=THEME, css=CSS)
