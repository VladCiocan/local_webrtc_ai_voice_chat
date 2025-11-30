# test_capture.py
import sounddevice as sd
import numpy as np

def callback(indata, frames, time, status):
    if status:
        print(status)
    volume_norm = np.linalg.norm(indata) * 10
    print(f"🎤 Volume: {volume_norm:.2f}")

# Alege ID-ul corect din listă (ex: 2)
device_id = 1  # 🔁 înlocuiește cu ID-ul tău de microfon

print(f"▶️  Ascult pe dispozitivul {device_id}... Vorbește 5 secunde.")
try:
    with sd.InputStream(device=device_id, channels=1, samplerate=16000, callback=callback):
        sd.sleep(5000)
    print("✅ Captură completă.")
except Exception as e:
    print(f"❌ Eroare: {e}")