from stt import _whisper_model
from tts import _piper_voice
from llm import _tokenizer, _model

def preload_all():
    _ = _whisper_model
    _ = _piper_voice
    _ = _tokenizer
    _ = _model
