import io
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

_whisper_model = WhisperModel("large-v3", device="cuda", compute_type="float16")

async def transcribe_audio(pcm_bytes: bytes, sample_rate: int = 16000) -> str:
    if len(pcm_bytes) == 0:
        return ""
    audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format='WAV', subtype='PCM_16')
    buffer.seek(0)
    segments, _ = _whisper_model.transcribe(buffer, beam_size=5, language="ro", without_timestamps=True)
    return " ".join(seg.text.strip() for seg in segments).strip()
