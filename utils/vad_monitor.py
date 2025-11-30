# vad_monitor.py
import webrtcvad
import sounddevice as sd
import numpy as np
import time

# Configurări
SAMPLE_RATE = 16000          # webrtcvad suportă doar 8k/16k/32k/48k — 16k e ideal
FRAME_DURATION_MS = 30       # 10, 20 sau 30 ms (webrtcvad cere multiplu de 10)
FRAME_SIZE = int(SAMPLE_RATE * FRAME_DURATION_MS / 1000)  # ex: 480 @ 16kHz, 30ms

# Inițializează VAD (mode=2 = balansat între sensibilitate și zgomot)
vad = webrtcvad.Vad(2)

# Alege dispozitivul corect (din listă anterioară: [1] 'Microphone (Realtek(R) Audio)')
DEVICE_ID = 1  # 🔁 modifică dacă ai alt microfon

print(f"▶️  Ascult pe dispozitivul {DEVICE_ID} ({FRAME_DURATION_MS}ms/frame)...")
print("Vorbește natural. Apasă Ctrl+C pentru a opri.")
print("\nTimp        | Volum RMS | VAD | Formă semnal (~30ms)")
print("-" * 55)

try:
    def audio_callback(indata, frames, time_info, status):
        if status:
            print("⚠️", status)

        # Convert la int16 pentru VAD
        audio_int16 = (indata[:, 0] * 32767).astype(np.int16)  # canal 0
        bytes_30ms = audio_int16[:FRAME_SIZE].tobytes()

        # VAD
        is_speech = vad.is_speech(bytes_30ms, SAMPLE_RATE)

        # Volum RMS (Root Mean Square) — măsoară intensitatea sonoră
        rms = np.sqrt(np.mean(indata[:, 0] ** 2)) if len(indata) > 0 else 0

        # Mini-waveform ASCII (pentru vizualizare rapidă)
        if len(indata) >= FRAME_SIZE:
            sample = indata[:FRAME_SIZE, 0]
            # Normalizează la [-1, 1] → [-10, 10]
            bars = ''.join(['█' if x > 0.1 else ' ' if abs(x) < 0.05 else '░' for x in sample[::max(1, FRAME_SIZE//20)]])
        else:
            bars = "?"

        now = time.strftime("%H:%M:%S")
        vad_sym = "🗣️" if is_speech else "🔇"
        print(f"{now} | {rms:8.4f} | {vad_sym} | {bars}")

    # Rulează 10 secunde (sau Ctrl+C)
    with sd.InputStream(
        device=DEVICE_ID,
        channels=1,
        samplerate=SAMPLE_RATE,
        blocksize=FRAME_SIZE,
        callback=audio_callback
    ):
        sd.sleep(10000)

except KeyboardInterrupt:
    print("\n⏹️  Oprit.")
except Exception as e:
    print(f"❌ Eroare: {e}")
    print("🔍 Verifică: microfonul e activ? Nu e muted în Windows?")