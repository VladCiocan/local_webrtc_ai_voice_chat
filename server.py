import asyncio
import logging
import os
import json
from aiohttp import web, WSMsgType
from aiortc import RTCPeerConnection, RTCSessionDescription, AudioStreamTrack
from aiortc.mediastreams import MediaStreamError
import numpy as np
import time
import torch
from torchaudio.transforms import Resample

from vad import get_vad
from stt import transcribe_audio
from llm import stream_response
from tts import text_to_speech_stream
from voice_filter import voice_filter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("voice-agent")

class SpeechTurnBuffer:
    def __init__(self):
        self.vad_buffer = bytearray()
        self.record_buffer = bytearray()
        self.speech_detected = False
        self.last_speech_time = 0

    def add_pcm_chunk(self, pcm_bytes: bytes):
        self.vad_buffer.extend(pcm_bytes)
        self.record_buffer.extend(pcm_bytes)
        BYTES = 960
        if len(self.vad_buffer) < BYTES:
            return None
        frame = bytes(self.vad_buffer[:BYTES])
        self.vad_buffer = self.vad_buffer[BYTES:]
        vad = get_vad()
        try:
            is_speech = vad.is_speech(frame, 16000)
        except:
            is_speech = False
        now = time.time()
        if is_speech:
            self.speech_detected = True
            self.last_speech_time = now
        elif self.speech_detected and (now - self.last_speech_time) > 0.8:
            audio = bytes(self.record_buffer)
            self.record_buffer.clear()
            self.speech_detected = False
            self.last_speech_time = 0
            return audio
        return None

class TTSAudioTrack(AudioStreamTrack):
    kind = "audio"
    def __init__(self):
        super().__init__()
        self._queue = asyncio.Queue()
        self._sample_rate = 22050
        self._timestamp = 0

    async def add_audio_chunk(self, pcm_bytes: bytes):
        await self._queue.put(pcm_bytes)

    async def recv(self):
        pcm_bytes = await self._queue.get()
        if not pcm_bytes:
            raise MediaStreamError
        audio = np.frombuffer(pcm_bytes, dtype=np.int16)
        from aiortc.contrib.media import AudioFrame
        frame = AudioFrame.from_ndarray(audio.reshape(1, -1), sample_rate=self._sample_rate, format="s16")
        frame.pts = self._timestamp
        frame.time_base = 1 / self._sample_rate
        self._timestamp += len(audio)
        return frame

class VoiceAgentPC:
    def __init__(self, ws):
        self.pc = RTCPeerConnection()
        self.ws = ws
        self.tts_track = TTSAudioTrack()
        self.processing = False
        self.enrolled = False
        self.enroll_buffer = []
        self.pc.addTrack(self.tts_track)

        @self.pc.on("track")
        async def on_track(track):
            if track.kind == "audio":
                asyncio.create_task(self._process_audio_track(track))

        @self.pc.on("iceconnectionstatechange")
        async def on_ice_state():
            if self.pc.iceConnectionState in ["failed", "closed", "disconnected"]:
                await self.pc.close()

    async def send_status(self, text):
        await self.ws.send_str(json.dumps({"type": "status", "text": text}))

    async def _process_audio_track(self, track):
        speech_buffer = SpeechTurnBuffer()
        await self.send_status("Spune ceva pentru înrolarea vocii...")
        while True:
            try:
                frame = await track.recv()
            except MediaStreamError:
                continue

            audio_np = frame.to_ndarray()
            if audio_np.size == 0:
                continue
            if audio_np.ndim > 1:
                audio_np = audio_np.mean(axis=0)

            orig_sr = frame.sample_rate
            target_sr = 16000
            if orig_sr != target_sr:
                audio_tensor = torch.from_numpy(audio_np).float()
                resampled = Resample(orig_sr, target_sr)(audio_tensor)
                audio_np = resampled.numpy()

            m = np.max(np.abs(audio_np))
            if m > 0:
                audio_np = audio_np / m

            if not self.enrolled:
                self.enroll_buffer.append(audio_np)
                if len(self.enroll_buffer) >= 50:
                    data = np.concatenate(self.enroll_buffer)
                    voice_filter.enroll(data, 16000)
                    self.enrolled = True
                    await self.send_status("Vocea ta a fost înrolată. Poți vorbi acum.")
                continue

            audio_int16 = (audio_np * 30000).astype(np.int16)
            pcm_bytes = audio_int16.tobytes()

            audio_to_process = speech_buffer.add_pcm_chunk(pcm_bytes)

            if audio_to_process and not self.processing:
                asyncio.create_task(self._handle_speech_turn(audio_to_process))

    async def _handle_speech_turn(self, audio_bytes: bytes):
        if self.processing:
            return
        self.processing = True
        try:
            await self.send_status("Procesez vocea...")
            audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
            audio_float = audio_int16.astype(np.float32) / 32767.0
            if not voice_filter.is_user_voice(audio_float, 16000):
                await self.send_status("Voce respinsă (nu este vocea utilizatorului).")
                return
            if len(audio_bytes) < 8000:
                return
            await self.send_status("Transcriu...")
            text = await transcribe_audio(audio_bytes, sample_rate=16000)
            await self.ws.send_str(json.dumps({"type": "transcript", "text": text}))
            if not text or len(text) < 3:
                return
            await self.send_status("Generez răspuns...")
            async for sentence in stream_response(text):
                await self.ws.send_str(json.dumps({"type": "llm", "text": sentence}))
                await self.send_status("Vorbesc...")
                async for pcm_chunk in text_to_speech_stream(sentence, speed=0.95):
                    await self.tts_track.add_audio_chunk(pcm_chunk)
        except Exception as e:
            logger.exception(f"Pipeline error: {e}")
        finally:
            self.processing = False

routes = web.RouteTableDef()

@routes.get("/ws")
async def websocket_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    agent = VoiceAgentPC(ws)
    async for msg in ws:
        if msg.type == WSMsgType.TEXT:
            pass
    return ws

@routes.get("/")
async def index(request):
    return web.FileResponse("./static/index.html")

@routes.post("/offer")
async def offer(request):
    params = await request.json()
    offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])
    ws = request.app["ws"]
    agent = VoiceAgentPC(ws)
    await agent.pc.setRemoteDescription(offer)
    answer = await agent.pc.createAnswer()
    await agent.pc.setLocalDescription(answer)
    return web.json_response({"sdp": agent.pc.localDescription.sdp, "type": agent.pc.localDescription.type})

if __name__ == "__main__":
    app = web.Application()
    app["ws"] = None
    app.add_routes(routes)
    web.run_app(app, host="0.0.0.0", port=8080)
