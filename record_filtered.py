import numpy as np
import sounddevice as sd
import threading
import queue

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

def record_until_speech_filtered(vad, voice_filter, silence_timeout_frames=36, silence_threshold=0.003):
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
