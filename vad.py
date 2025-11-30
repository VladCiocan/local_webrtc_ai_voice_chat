import webrtcvad
import numpy as np

class VoiceActivityDetector:
    def __init__(self, mode=2, sample_rate=16000, frame_duration_ms=30):
        self.vad = webrtcvad.Vad(mode)
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.frame_size = int(sample_rate * frame_duration_ms / 1000)

    def is_speech(self, audio_bytes: bytes) -> bool:
        if len(audio_bytes) < self.frame_size * 2:
            return False
        return self.vad.is_speech(audio_bytes[:self.frame_size * 2], self.sample_rate)

_vad = VoiceActivityDetector(mode=2, sample_rate=16000, frame_duration_ms=30)


def get_vad():
    return _vad
