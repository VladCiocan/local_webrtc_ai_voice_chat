# 1. Activeaza mediul
 conda create -n voice-pipe python==3.11
conda activate voice-pipe

# 2. Instaleaza dependinte
pip install aiortc aiohttp faster-whisper silero-vad transformers accelerate torch torchaudio soundfile
pip install piper-tts  
pip install webrtcvad

# 3. Ruleaza
python server.py