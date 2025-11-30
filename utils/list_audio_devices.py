# list_audio_devices.py
import sounddevice as sd

print("🔍 Dispozitive audio disponibile:")
devices = sd.query_devices()

for i, dev in enumerate(devices):
    inout = []
    if dev['max_input_channels'] > 0:
        inout.append("IN")
    if dev['max_output_channels'] > 0:
        inout.append("OUT")
    print(f"[{i}] {' | '.join(inout)} '{dev['name']}' "
          f"({dev['max_input_channels']} in, {dev['max_output_channels']} out) "
          f"@ {dev['default_samplerate']} Hz")

print("\n✅ Recomandare: folosește un dispozitiv cu 'IN' și cel puțin 1 canal.")