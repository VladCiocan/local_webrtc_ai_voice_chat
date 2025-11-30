import asyncio
import threading
import queue
import numpy as np
import sounddevice as sd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("offline-test")

from preload_models import preload_all
from vad import get_vad
from voice_filter import voice_filter

vad = get_vad()
preload_all()

def enroll_user_voice(duration=2, sample_rate=16000):
    print("Spune ceva normal timp de 2 secunde pentru a înregistra vocea ta...")
    data = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
    sd.wait()
    audio = data.flatten()
    voice_filter.enroll(audio, sample_rate)
    print("Vocea ta a fost înregistrată.")

def capture_audio_filtered(
    out_queue,
    stop_event,
    vad,
    voice_filter,
    sample_rate=16000,
    frame_ms=30,
    silence_timeout_frames=36,
    silence_threshold=0.003,
):
    frame_samples = int(sample_rate * frame_ms / 1000)
    stream = sd.InputStream(samplerate=sample_rate, channels=1, dtype='int16', blocksize=frame_samples)
    stream.start()
    buffer = []
    speaking = False
    silence_count = 0
    while not stop_event.is_set():
        data, _ = stream.read(frame_samples)
        raw = data.tobytes()
        audio_nf = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32767.0
        energy = np.mean(np.abs(audio_nf))
        vad_ok = vad.is_speech(raw)
        user_ok = voice_filter.is_user_voice(audio_nf)
        is_speech = vad_ok and energy > silence_threshold and user_ok
        if is_speech:
            buffer.append(audio_nf)
            speaking = True
            silence_count = 0
        else:
            if speaking:
                silence_count += 1
                if silence_count >= silence_timeout_frames:
                    break
    stream.stop()
    if buffer:
        out_queue.put(np.concatenate(buffer))
    else:
        out_queue.put(None)

def record_until_speech_filtered(
    vad,
    voice_filter,
    silence_timeout_frames=36,
    silence_threshold=0.003
):
    q = queue.Queue()
    stop_evt = threading.Event()
    t = threading.Thread(
        target=capture_audio_filtered,
        args=(q, stop_evt),
        kwargs=dict(
            vad=vad,
            voice_filter=voice_filter,
            silence_timeout_frames=silence_timeout_frames,
            silence_threshold=silence_threshold
        ),
        daemon=True
    )
    t.start()
    t.join()
    return q.get()

async def transcribe_audio(audio_np, sample_rate=16000):
    from stt import transcribe_audio as stt_transcribe
    pcm = (np.clip(audio_np, -1, 1) * 32767).astype(np.int16)
    text = await stt_transcribe(pcm.tobytes(), sample_rate=sample_rate)
    logger.info(f"STT: '{text}'")
    return text

async def generate_response(text):
    from llm import stream_response
    final = ""
    async for s in stream_response(text):
        final += s + " "
        logger.info(f"LLM: '{s}'")
    return final.strip()

async def speak_text(text):
    from tts import text_to_speech_stream
    pcm = []
    async for chunk in text_to_speech_stream(text, speed=0.95):
        if chunk:
            data = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32767.0
            pcm.append(data)
    if pcm:
        audio = np.concatenate(pcm)
        sd.play(audio, 22050)
        sd.wait()

async def main():
    enroll_user_voice()
    print("Poți vorbi acum...")
    while True:
        print("Aștept vocea ta...")
        audio = record_until_speech_filtered(
            vad=vad,
            voice_filter=voice_filter,
            silence_timeout_frames=36,
            silence_threshold=0.003
        )
        if audio is None or len(audio) < 2000:
            continue
        print("Procesare voce...")
        text = await transcribe_audio(audio)
        if not text or len(text) < 2:
            continue
        print("Generez răspuns...")
        reply = await generate_response(text)
        if not reply:
            continue
        print("Vorbesc...")
        await speak_text(reply)
        print("Poți vorbi din nou...")

if __name__ == "__main__":
    asyncio.run(main())
