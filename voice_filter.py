import numpy as np
from resemblyzer import VoiceEncoder
import librosa

class VoiceFilter:
    def __init__(self, threshold=0.75, target_rate=16000):
        self.encoder = VoiceEncoder()
        self.reference = None
        self.threshold = threshold
        self.target_rate = target_rate

    def _prepare(self, audio, sample_rate):
        if sample_rate != self.target_rate:
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=self.target_rate)
        if np.abs(audio).max() > 1:
            audio = audio / 32767.0
        return audio.astype(np.float32)

    def enroll(self, audio, sample_rate=16000):
        audio = self._prepare(audio, sample_rate)
        self.reference = self.encoder.embed_utterance(audio)

    def is_user_voice(self, audio, sample_rate=16000):
        audio = self._prepare(audio, sample_rate)
        emb = self.encoder.embed_utterance(audio)
        score = np.dot(self.reference, emb) / (np.linalg.norm(self.reference) * np.linalg.norm(emb))
        return score >= self.threshold

voice_filter = VoiceFilter()
