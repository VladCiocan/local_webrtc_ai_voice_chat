# test_vad_in_server_style.py — FIXAT
import webrtcvad
import sounddevice as sd
import numpy as np
from torchaudio.transforms import Resample
import torch

vad = webrtcvad.Vad(2)

def normalize_and_boost(audio_float):
    audio_float = np.clip(audio_float, -1, 1)
    max_val = np.max(np.abs(audio_float))
    if max_val > 0.001:
        audio_float = audio_float / max_val * 0.8
    return audio_float

def test_frame(audio_float_16k):
    audio_boosted = normalize_and_boost(audio_float_16k)
    audio_int16 = (audio_boosted * 32767).astype(np.int16)
    frame = audio_int16[:480].tobytes()  # 30ms @ 16kHz
    try:
        return vad.is_speech(frame, 16000)
    except:
        return False

print("🎤 Folosesc dispozitivul 1: 'Microphone (Realtek(R) Audio)'")
print("Vorbește 'test' clar în următoarele 5 secunde...")

# Captură la 44100 Hz (nativ pentru dispozitivul tău)
rec = sd.rec(int(5 * 44100), samplerate=44100, channels=1, dtype='float32', device=1)
sd.wait()

# Resample la 16000 Hz
resampler = Resample(44100, 16000)
audio_16k = resampler(torch.from_numpy(rec[:, 0])).numpy()

# Testăm frame-cu-frame
for i in range(0, len(audio_16k) - 480, 480):
    chunk = audio_16k[i:i+480]
    rms = np.sqrt(np.mean(chunk**2))
    speech = test_frame(chunk)
    if rms > 0.001 or speech:
        print(f"[{i//480:2d}] RMS={rms:.4f} → VAD={speech}")