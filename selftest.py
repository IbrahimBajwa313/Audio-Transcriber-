"""Self-check: GPU model loads, a file transcribes, the meeting recorder captures audio.
Usage: .venv\\Scripts\\python.exe selftest.py path\\to\\speech.wav"""
import sys, time, wave
import app

m = app.get_model()
assert m.model.device == "cuda", f"model is on {m.model.device}, not the GPU"
*_, (text, out, _status) = app.transcribe(sys.argv[1], "auto")
print(text)
assert out and "budget" in text.lower(), "transcript missing expected words"

print("Recorder: 3 s test...")
msg = app.rec.start(); print(msg)
assert not msg.startswith("Error"), msg
time.sleep(3)
path = app.rec.stop()
with wave.open(path) as w:
    secs = w.getnframes() / w.getframerate()
print(f"Recorded {secs:.1f}s to {path}")
assert secs > 2, "recorder captured too little audio"
print("ALL OK")
