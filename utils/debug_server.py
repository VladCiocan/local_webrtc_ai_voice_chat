# debug_server.py
import asyncio
import logging
import os
import numpy as np
from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription, AudioStreamTrack
from aiortc.mediastreams import MediaStreamError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("debug")


class DebugAudioTrack(AudioStreamTrack):
    kind = "audio"

    def __init__(self):
        super().__init__()
        self._sample_rate = 22050
        self._timestamp = 0

    async def recv(self):
        # Trimite tăcere ca să forțăm browserul să păstreze conexiunea
        import numpy as np
        silent = np.zeros(441, dtype=np.int16)  # 20ms @ 22050Hz
        from aiortc.contrib.media import AudioFrame
        frame = AudioFrame.from_ndarray(silent.reshape(1, -1), sample_rate=self._sample_rate, format="s16")
        frame.pts = self._timestamp
        frame.time_base = 1 / self._sample_rate
        self._timestamp += len(silent)
        return frame


class DebugPC:
    def __init__(self):
        self.pc = RTCPeerConnection()
        self.pc.addTrack(DebugAudioTrack())
        self.frame_count = 0

        @self.pc.on("track")
        async def on_track(track):
            if track.kind == "audio":
                logger.info(f"🎧 Receiving audio track: {track}")
                asyncio.create_task(self._process_audio(track))

    async def _process_audio(self, track):
        try:
            while True:
                frame = await track.recv()
                self.frame_count += 1

                # Analiză frame
                audio_np = frame.to_ndarray()  # shape: (channels, samples)
                if audio_np.ndim > 1:
                    audio_np = audio_np.mean(axis=0)  # stereo → mono

                orig_sr = frame.sample_rate
                rms = np.sqrt(np.mean(audio_np ** 2))
                peak = np.max(np.abs(audio_np))

                print(f"[{self.frame_count:3d}] "
                      f"SR={orig_sr:5d}Hz | "
                      f"samples={len(audio_np):4d} | "
                      f"RMS={rms:6.4f} | "
                      f"Peak={peak:6.4f}")

                # Dacă e semnal relevant, salvăm un mic clip
                if rms > 0.01 and self.frame_count % 10 == 0:
                    filename = f"debug_frame_{self.frame_count}.raw"
                    audio_np.astype(np.float32).tofile(filename)
                    print(f"    💾 Saved {filename} (float32 raw, mono)")

        except MediaStreamError:
            logger.info("⏹️ Audio track ended")
        except Exception as e:
            logger.exception(f"🎧 Error: {e}")


routes = web.RouteTableDef()


@routes.get("/")
async def index(request):
    return web.Response(text="""
<!DOCTYPE html>
<html><head><title>Debug Audio</title></head><body>
<h2>🎙️ Debug Audio Capture</h2>
<button id="start">▶️ Start</button>
<button id="stop" disabled>⏹️ Stop</button>
<div id="log"></div>
<script>
const start=document.getElementById('start'),stop=document.getElementById('stop'),log=document.getElementById('log');
let pc, ctx;
start.onclick=async()=>{
    // 🔑 Activează AudioContext explicit (user gesture required)
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    
    pc=new RTCPeerConnection({iceServers:[{urls:'stun:stun.l.google.com:19302'}]});
    
    // 🔑 Creează și redă un stream de ieșire (chiar tăcere)
    const gain = ctx.createGain();
    gain.gain.value = 0; // tăcere
    const dst = ctx.createMediaStreamDestination();
    gain.connect(dst);
    gain.connect(ctx.destination); // 🔑 conectează și la speaker (ca să fie "activ")
    pc.addTrack(dst.stream.getAudioTracks()[0], dst.stream);
    
    const stream = await navigator.mediaDevices.getUserMedia({audio: true});
    stream.getTracks().forEach(t => {
        t.enabled = true;
        pc.addTrack(t, stream);
    });
    
    pc.oniceconnectionstatechange = () => {
        if (pc.iceConnectionState === 'connected') {
            log.innerHTML += "<div>✅ ICE Connected</div>";
        }
    };
    
    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    const res = await fetch('/offer', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({sdp: offer.sdp, type: offer.type})
    });
    await pc.setRemoteDescription(await res.json());
    log.innerHTML += "<div>📡 Offer/Answer done</div>";
};
stop.onclick = () => {
    if (pc) { pc.close(); pc = null; }
    if (ctx) { ctx.close(); ctx = null; }
    log.innerHTML += "<div>🛑 Stopped</div>";
};
</script></body></html>
""", content_type="text/html")


@routes.post("/offer")
async def offer(request):
    params = await request.json()
    pc = DebugPC()
    await pc.pc.setRemoteDescription(RTCSessionDescription(sdp=params["sdp"], type=params["type"]))
    answer = await pc.pc.createAnswer()
    await pc.pc.setLocalDescription(answer)
    return web.json_response({"sdp": answer.sdp, "type": answer.type})


if __name__ == "__main__":
    app = web.Application()
    app.add_routes(routes)
    print("🔍 Debug server running at http://localhost:8080")
    web.run_app(app, host="0.0.0.0", port=8080)