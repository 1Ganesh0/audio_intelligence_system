import time
import numpy as np

from src.audio.capture import AudioStream
from src.audio.buffer import AudioBuffer
from src.features.extract import compute_spectrogram

# Config
SAMPLE_RATE = 16000
BUFFER_DURATION = 1  # seconds
BUFFER_SIZE = SAMPLE_RATE * BUFFER_DURATION

# Initialize buffer
buffer = AudioBuffer(BUFFER_SIZE)

def audio_callback(indata, frames, time_info, status):
    if status:
        print("Status:", status)

    try:
        print("Callback running...")  # Debug

        # Convert to mono
        audio = indata[:, 0]

        # Update rolling buffer
        buffer.update(audio)

        # Get full buffer
        full_audio = buffer.get()

        # Compute spectrogram
        spec = compute_spectrogram(full_audio, sr=SAMPLE_RATE)

        # Print shape + value range (useful insight)
        print(f"Spec shape: {spec.shape}, min: {spec.min():.2f}, max: {spec.max():.2f}")

    except Exception as e:
        print("ERROR in callback:", e)


if __name__ == "__main__":
    stream = AudioStream(samplerate=SAMPLE_RATE)

    print("🎙️ Streaming + Processing... (Ctrl+C to stop)")

    try:
        stream.start(audio_callback)

        # Prevent CPU overload
        while True:
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\nStopping...")
        stream.stop()