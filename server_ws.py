# server_ws.py (browser-only, WebSocket audio + wake-word "Xenia")
import asyncio
import json
import logging
import os
import time

import numpy as np
import torch
from aiohttp import web, WSMsgType
from torchaudio.transforms import Resample

from vad import get_vad
from stt import transcribe_audio
from llm import stream_response
from tts import text_to_speech_stream
from utils.wakeword import apply_wakeword

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("voice-agent-ws")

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

class WSAgent:
    def __init__(self, ws):
        self.ws = ws
        self.speech_buffer = SpeechTurnBuffer()
        self.client_sr = None
        self.processing = False

    async def send_status(self, text):
        await self.ws.send_str(json.dumps({"type": "status", "text": text}))

    async def handle_text(self, data: str):
        try:
            msg = json.loads(data)
        except:
            return
        t = msg.get("type")
        if t == "config":
            self.client_sr = int(msg.get("sampleRate", 48000))

    async def handle_binary(self, data: bytes):
        if self.client_sr is None:
            self.client_sr = 48000
        audio_np = np.frombuffer(data, dtype=np.float32)
        if audio_np.size == 0:
            return
        if self.client_sr != 16000:
            audio_tensor = torch.from_numpy(audio_np).float()
            resampled = Resample(self.client_sr, 16000)(audio_tensor)
            audio_np = resampled.numpy()
        m = np.max(np.abs(audio_np))
        if m > 0:
            audio_np = audio_np / m
        audio_int16 = (audio_np * 30000).astype(np.int16)
        pcm_bytes = audio_int16.tobytes()
        audio_to_process = self.speech_buffer.add_pcm_chunk(pcm_bytes)
        if audio_to_process and not self.processing:
            asyncio.create_task(self._handle_speech_turn(audio_to_process))

    async def _handle_speech_turn(self, audio_bytes: bytes):
        if self.processing:
            return
        self.processing = True
        try:
            if len(audio_bytes) < 8000:
                return
            await self.send_status("Transcriu...")
            text = await transcribe_audio(audio_bytes, sample_rate=16000)
            await self.ws.send_str(json.dumps({"type": "transcript", "text": text}))
            if not text or len(text) < 3:
                return
            wake_ok, content = apply_wakeword(text)
            if not wake_ok or len(content) < 1:
                await self.send_status("Wake-word lipsă sau invalidă.")
                return
            await self.send_status("Generez răspuns...")
            async for sentence in stream_response(content):
                await self.ws.send_str(json.dumps({"type": "llm", "text": sentence}))
                await self.send_status("Vorbesc...")
                async for pcm_chunk in text_to_speech_stream(sentence, speed=0.95):
                    await self.ws.send_bytes(pcm_chunk)
        except Exception as e:
            logger.exception(f"WS pipeline error: {e}")
        finally:
            self.processing = False

routes = web.RouteTableDef()

@routes.get("/ws")
async def ws_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    agent = WSAgent(ws)
    await agent.send_status("Conexiune WebSocket deschisă.")
    async for msg in ws:
        if msg.type == WSMsgType.TEXT:
            await agent.handle_text(msg.data)
        elif msg.type == WSMsgType.BINARY:
            await agent.handle_binary(msg.data)
    return ws

@routes.get("/")
async def index(request):
    return web.FileResponse("./static/ws_client.html")
@routes.get("/processor.js")
async def processor_js(request):
    return web.FileResponse("./static/processor.js")

if __name__ == "__main__":
    app = web.Application()
    app.add_routes(routes)
    os.makedirs("static", exist_ok=True)
    if not os.path.exists("static/ws_client.html"):
        with open("static/ws_client.html", "w", encoding="utf-8") as f:
            f.write("")
    web.run_app(app, host="0.0.0.0", port=8080)
