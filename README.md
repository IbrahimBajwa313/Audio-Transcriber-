# 🎙️ Audio Transcriber

**Turn long lectures and meetings into timestamped text, entirely on your own computer.**

Online transcription tools often struggle with long recordings: upload limits, split files, queues and subscriptions. This app runs [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) locally on your NVIDIA GPU, so a 70-minute lecture is transcribed in one go, privately and for free.

![Audio Transcriber screenshot](docs/screenshot.png)

## ⚡ Performance

| Audio | Hardware | Time | Speed |
|---|---|---|---|
| 68-minute lecture (mp3, 65 MB) | RTX 4060 Laptop GPU (8 GB) | **5 min 40 s** | **~12× faster than real time** |

## ✨ Features

- **Long audio, one pass.** No file splitting or length limits. Tested on lectures over an hour long.
- **Timestamps on every line,** e.g. `[00:12:31] ...`, so you can jump back to any part of the recording.
- **Live progress.** Lines appear as they're transcribed, with a status like `00:12:30 / 01:07:56 (18%)`.
- **Meeting recorder.** Captures your **microphone and system audio** (the other people on Zoom, Google Meet or Teams), then transcribes the whole meeting.
- **Crash-safe recording.** Audio is written to disk as it records, so nothing is lost if the app closes.
- **Fully offline and private.** After the one-time model download, nothing leaves your computer.
- **Meeting notes.** One click turns a transcript into English notes (summary, decisions, action items, figures) with a local LLM via [Ollama](https://ollama.com).
- **Urdu by default,** or pick another language (English, Hindi, Arabic, Punjabi and more). Auto-detect is available but often mistakes spoken Urdu for Hindi.
- **Accepts almost any format:** mp3, wav, m4a, mp4, ogg, flac and others.
- **One-click start** on Windows with `start.bat`.

## 🖥️ Requirements

- Windows 10/11 (the meeting recorder uses Windows audio loopback; file transcription is cross-platform)
- NVIDIA GPU with a recent driver. 6 GB+ VRAM recommended; it falls back to the CPU (much slower) if no GPU is found.
- Python 3.10 or newer (tested on 3.13)
- About 2 GB of disk space for the CUDA libraries, plus 3 GB for the model

No separate CUDA Toolkit or FFmpeg install is needed. The CUDA libraries come from pip, and audio decoding is built in.

## 🚀 Installation

```bash
git clone https://github.com/IbrahimBajwa313/Audio-Transcriber-.git
cd Audio-Transcriber-
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## ▶️ Usage

Double-click **`start.bat`**, or run:

```bash
python app.py
```

The first start downloads the model (about 3 GB) into `models/`. After that, the app loads in about 20 seconds and opens **http://127.0.0.1:7860** in your browser.

> Keep the console window open while you use the app. Closing it stops the server, and the page shows *"Connection to the server was lost"*.

### 📁 Transcribe a file
1. Open the **Upload audio / video** tab and drop in your file.
2. Click **Transcribe**. The transcript fills in line by line.
3. Click **Copy**, or **Download transcript (.txt)**.

### 🔴 Record a meeting
1. Open the **Record meeting** tab and click **Start recording** before the call begins.
2. Click **Stop & transcribe** when it ends.
3. Download the transcript and, if you want it, the `.wav` recording.

The recorder uses your Windows **default** microphone and speakers. If you switch to headphones, set them as the default output, or the other people won't be captured.

### 📝 Meeting notes
After a transcript appears, click **Make meeting notes**. The notes stream in under the transcript and can be downloaded as `.md`. This needs [Ollama](https://ollama.com) running with `gemma4:e4b` (`ollama pull gemma4:e4b`). Use another model with `set NOTES_MODEL=<name>`. A 16-minute meeting takes about a minute.

### Where files are saved

| Folder | Contents |
|---|---|
| `transcripts/` | Every transcript, as `.txt`, and notes, as `notes_*.md` |
| `recordings/` | Meeting recordings, as `.wav` |
| `models/` | The downloaded Whisper model |

## ⚙️ Changing the model

The default is `large-v3`, the most accurate model, and much better than `large-v3-turbo` on Urdu and other less common languages. To use another model, set `WHISPER_MODEL` before starting:

```bash
set WHISPER_MODEL=large-v3
python app.py
```

| Model | Notes |
| `large-v3` | Default. Most accurate, needed for good Urdu |
| `large-v3-turbo` | About 2–3× faster; fine for English, poor on Urdu |
| `large-v3` | Slightly more accurate, about 2–3× slower |
| `medium`, `small` | Faster and lighter; for smaller GPUs or the CPU |
| `distil-large-v3` | Very fast; English only |

## 🧪 Self-test

Checks that the model runs on the GPU, that a file transcribes, and that the meeting recorder captures audio:

```bash
.venv\Scripts\python.exe selftest.py path\to\any_speech.wav
```

It prints `ALL OK` when everything works.

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| *"Connection to the server was lost"* | The console window was closed, or the app stopped. Start it again. |
| `No module named 'faster_whisper'` | Install the requirements into `.venv` (see Installation). `app.py` switches to `.venv` automatically. |
| `GPU load failed ... falling back to CPU` | Update your NVIDIA driver. Check that `nvidia-smi` works. |
| `open() got an unexpected keyword argument 'metadata_errors'` | PyAV is too new. Run `pip install "av<17"`. |
| Hugging Face `401` error while downloading | Handled already: the model is public and the app never sends a saved token. |
| The meeting transcript only has your voice | Set your headphones or speakers as the Windows **default** output device. |
| Random words at the very end of a transcript | Whisper sometimes invents text over music or silence. The speech before it is unaffected. |

## 🧩 How it works

- **[Faster-Whisper](https://github.com/SYSTRAN/faster-whisper)** (a CTranslate2 build of OpenAI Whisper) runs `large-v3` in **float16 on CUDA**.
- **Voice activity detection** skips silence, which speeds up long lectures and reduces made-up text.
- **[Gradio](https://www.gradio.app/)** provides the web interface and streams the transcript as it's produced.
- **[SoundCard](https://github.com/bastibe/SoundCard)** records the microphone and WASAPI loopback (system audio) and mixes them into one 16 kHz track.

## 📂 Project structure

```
app.py            # The whole app: model loading, transcription, recorder, UI
selftest.py       # End-to-end check (GPU, transcription, recorder)
start.bat         # One-click launcher for Windows
requirements.txt  # Pinned, tested dependency versions
```

## ⚠️ Known limitations

- Transcription runs after recording stops, not live during the call.
- It doesn't label speakers (no "Speaker 1 / Speaker 2").
- The meeting recorder works on Windows only.

---

Built to turn hours of recorded lectures into notes-ready text without the waiting. Feedback and contributions are welcome!
