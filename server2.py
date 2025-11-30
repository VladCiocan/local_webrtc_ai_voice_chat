import asyncio
import json
import logging
from fractions import Fraction
import os

import av
import librosa
import numpy as np
import soundfile as sf
from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription, MediaStreamTrack
from aiortc.mediastreams import AudioFrame

from preload_models import preload_all
from vad import get_vad
from voice_filter import voice_filter
from stt import transcribe_audio as stt_transcribe
from llm import stream_response
from tts import text_to_speech_stream

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("xenia-webrtc")

preload_all()
vad = get_vad()
pcs = set()

UTT_DIR = "utterances"
os.makedirs(UTT_DIR, exist_ok=True)
UTT_ID = 0


class TTSAudioTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(self, sample_rate_in=16000, sample_rate_out=48000):
        super().__init__()
        self.sample_rate_in = sample_rate_in
        self.sample_rate_out = sample_rate_out
        self.queue = asyncio.Queue()
        self._buffer = b""
        self._pts = 0
        self._time_base = Fraction(1, self.sample_rate_out)

    async def enqueue(self, chunk_bytes):
        if chunk_bytes:
            await self.queue.put(chunk_bytes)

    async def recv(self):
        frame_samples = int(self.sample_rate_in * 0.02)  # ex: 22050 * 0.02 = 441
        frame_bytes = frame_samples * 2  # int16: 2 bytes/sample
        while len(self._buffer) < frame_bytes:
            chunk = await self.queue.get()
            if chunk is None:
                await asyncio.sleep(0.02)
                continue
            self._buffer += chunk
        raw = self._buffer[:frame_bytes]
        self._buffer = self._buffer[frame_bytes:]

        # Transformă bytes → int16 → float32 [-1, 1]
        pcm_in = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32767.0

        # ✅ Resample corect: 22050 → 48000
        pcm_out = librosa.resample(pcm_in, orig_sr=self.sample_rate_in, target_sr=self.sample_rate_out)
        pcm_out = np.clip(pcm_out, -1.0, 1.0)

        # Convertire finală la int16 pentru WebRTC
        pcm_i16 = (pcm_out * 32767.0).astype(np.int16)
        array = pcm_i16.reshape(1, -1)
        frame = AudioFrame.from_ndarray(array, format="s16", layout="mono")
        frame.sample_rate = self.sample_rate_out  # 48000
        frame.pts = self._pts
        frame.time_base = self._time_base
        self._pts += frame.samples
        return frame


class UtteranceDetector:
    def __init__(self, vad_obj, voice_filter_obj, sample_rate=16000, frame_ms=30, silence_timeout_frames=36, silence_threshold=0.003):
        self.vad = vad_obj
        self.voice_filter = voice_filter_obj
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_samples = int(sample_rate * frame_ms / 1000)
        self.silence_timeout_frames = silence_timeout_frames
        self.silence_threshold = silence_threshold
        self.buffer = []
        self.speaking = False
        self.silence_count = 0
        self.enrolled = False
        self.enroll_buffer = []

    def process_frame(self, pcm16_bytes):
        audio_nf = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32767.0
        energy = np.mean(np.abs(audio_nf))
        vad_ok = self.vad.is_speech(pcm16_bytes)
        if not self.enrolled:
            self.enroll_buffer.append(audio_nf)
            total_samples = sum(len(b) for b in self.enroll_buffer)
            if total_samples >= 2 * self.sample_rate:
                audio = np.concatenate(self.enroll_buffer)
                self.voice_filter.enroll(audio, self.sample_rate)
                self.enrolled = True
                self.enroll_buffer = []
            return None
        #user_ok = self.voice_filter.is_user_voice(audio_nf)
        is_speech = vad_ok and energy > self.silence_threshold #and user_ok
        if is_speech:
            self.buffer.append(audio_nf)
            self.speaking = True
            self.silence_count = 0
            return None
        if self.speaking:
            self.silence_count += 1
            if self.silence_count >= self.silence_timeout_frames:
                self.speaking = False
                self.silence_count = 0
                if self.buffer:
                    audio = np.concatenate(self.buffer)
                    self.buffer = []
                    return audio
        return None


async def process_utterance(audio_np, tts_track):
    global UTT_ID
    UTT_ID += 1
    fname = os.path.join(UTT_DIR, f"utterance_{UTT_ID:03d}.wav")
    #resampled = librosa.resample(audio_np, orig_sr=48000, target_sr=16000)
    pcm16 = (np.clip(audio_np, -1, 1) * 32767).astype(np.int16)
    # Salvează fișierul WAV cu rata de eșantionare 32000 Hz
    sf.write(fname, pcm16, 32000)
    logger.info(f"Saved utterance: {fname}")
    logger.info(f"Audio length: {len(audio_np)} samples, expected ~32000 for 2s at 16kHz")
    logger.info(f"Audio dtype: {audio_np.dtype}, min: {audio_np.min():.3f}, max: {audio_np.max():.3f}")
    logger.info(f"Audio sample rate: 32000 Hz")
    # Convert to int16 pentru STT (fără resampling)
    pcm = (np.clip(audio_np, -1, 1) * 32767).astype(np.int16)
    text = await stt_transcribe(pcm.tobytes(), sample_rate=16000)
    logger.info("STT: %s", text)
    if not text or len(text.strip()) < 2:
        return
    reply = ""
    async for s in stream_response(text):
        reply += s + " "
    reply = reply.strip()
    logger.info("LLM reply: %s", reply)
    if not reply:
        return
    async for chunk in text_to_speech_stream(reply, speed=1):
        if chunk:
            await tts_track.enqueue(chunk)
    await tts_track.enqueue(None)

async def handle_track(track, pc, tts_track):
    logger.info("TRACK RECEIVED: kind=%s", track.kind)
    if track.kind != "audio":
        return
    detector = UtteranceDetector(vad_obj=vad, voice_filter_obj=voice_filter)
    while True:
        frame = await track.recv()
        orig_sr = frame.sample_rate
        pcm = frame.to_ndarray()
        if pcm.ndim == 2:
            pcm = pcm.mean(axis=0)
        pcm_f32 = pcm.astype(np.float32) / 32767.0
        # Resample to 16000 Hz
        if not orig_sr or orig_sr < 8000:
            orig_sr = 48000  # fallback standard pentru WebRTC audio
            logger.warning(f"frame.sample_rate invalid ({frame.sample_rate}), folosim {orig_sr}")
        resampled = librosa.resample(pcm_f32, orig_sr=orig_sr, target_sr=16000)
        # Convert to int16
        pcm16 = (np.clip(resampled, -1, 1) * 32767).astype(np.int16).tobytes()
        audio_np = detector.process_frame(pcm16)
        if audio_np is not None and len(audio_np) > 2000:
            asyncio.create_task(process_utterance(audio_np, tts_track))


async def index(request):
    return web.FileResponse("static/index.html")


async def offer(request):
    params = await request.json()
    offer_sdp = params["sdp"]
    offer_type = params["type"]
    pc = RTCPeerConnection()
    pcs.add(pc)
    logger.info("Created PC %s", id(pc))
    tts_track = TTSAudioTrack(sample_rate_in=22050, sample_rate_out=48000)
    pc.addTrack(tts_track)

    @pc.on("iceconnectionstatechange")
    async def on_ice_state_change():
        logger.info("ICE state: %s", pc.iceConnectionState)
        if pc.iceConnectionState in ("failed", "closed", "disconnected"):
            await pc.close()
            pcs.discard(pc)

    @pc.on("track")
    def on_track(track):
        asyncio.create_task(handle_track(track, pc, tts_track))

    await pc.setRemoteDescription(RTCSessionDescription(sdp=offer_sdp, type=offer_type))
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)
    logger.info("Answer created")
    return web.json_response({"sdp": pc.localDescription.sdp, "type": pc.localDescription.type})


async def on_shutdown(app):
    coros = [pc.close() for pc in pcs]
    await asyncio.gather(*coros)
    pcs.clear()


def main():
    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_post("/offer", offer)
    app.on_shutdown.append(on_shutdown)
    web.run_app(app, host="0.0.0.0", port=8080)


if __name__ == "__main__":
    main()
