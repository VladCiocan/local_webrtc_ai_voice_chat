import asyncio
import logging

from piper import PiperVoice
import soundfile as sf
import numpy as np
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("voice-agent")

# Se încarcă modelul cu CUDA activat pentru performanță mai bună
_piper_voice = PiperVoice.load("models/ro_RO-mihai-medium.onnx", use_cuda=True)

async def text_to_speech_stream(text: str, speed: float = 1):
    if not text or not text.strip():
        return
    text = text.strip()
    if not text.endswith((".", "?", "!", "…")):
        text += "."

    voice = _piper_voice
    import inspect
    sig = inspect.signature(voice.synthesize)
    params = sig.parameters

    # Se încearcă folosirea corectă a parametrului pentru controlul vitezei
    kwargs = {}

    # Încearcă mai întâi length_scale_factor (uneori e numele corect)
    if "length_scale_factor" in params:
        kwargs["length_scale_factor"] = 1.0 / speed
    # Dacă nu există, încearcă length_scale
    elif "length_scale" in params:
        kwargs["length_scale"] = 1.0 / speed
    # Dacă niciunul nu există, atunci nu se setează viteză

    # Alți parametri opționali care pot fi susținuți
    if "noise_scale" in params:
        kwargs["noise_scale"] = 0.2 #0.667
    if "noise_w" in params:
        kwargs["noise_w"] = 0.8
    if "speaker_id" in params:
        kwargs["speaker_id"] = 0  # sau alt ID dacă există mai mulți speakeri

    result = voice.synthesize(text, **kwargs)
    all_bytes = bytearray()
    for chunk in result:
        if hasattr(chunk, "audio_int16_bytes"):
            b = chunk.audio_int16_bytes
        else:
            b = bytes(chunk)
        all_bytes.extend(b)

    # 🔹 Salvează pentru debugging

    audio_i16 = np.frombuffer(all_bytes, dtype=np.int16)
    audio_f32 = audio_i16.astype(np.float32) / 32767.0
    sf.write("debug_tts_output.wav", audio_f32, 22050)  # folosește sample rate-ul corect!
    logger.info(f"Saved debug_tts_output.wav: {len(audio_i16)} samples @ 22050 Hz")

    # Acum trimite chunk-urile ca înainte
    for i in range(0, len(all_bytes), 640):  # 320 eșantioane = 640 bytes
        yield all_bytes[i:i + 640]
