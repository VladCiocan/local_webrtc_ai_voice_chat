from piper import PiperVoice
import numpy as np

def to_bytes(x):
    if x is None:
        return None
    if isinstance(x, (bytes, bytearray)):
        return bytes(x)
    if isinstance(x, np.ndarray):
        return x.astype(np.int16).tobytes()
    if hasattr(x, "audio"):
        return to_bytes(x.audio)
    try:
        return bytes(x)
    except:
        return None

voice = PiperVoice.load(
    "models/ro_RO-mihai-medium.onnx",
    "models/ro_RO-mihai-medium.onnx.json",
    use_cuda=False
)

result = voice.synthesize("Salut! Acesta este un test.")

if isinstance(result, (bytes, bytearray)):
    audio_bytes = to_bytes(result)
else:
    first = next(iter(result))
    audio_bytes = to_bytes(first)

print("BYTES:", len(audio_bytes) if audio_bytes else 0)
