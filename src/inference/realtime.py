import torch
import torch.nn as nn
import numpy as np
import time

from src.audio.capture import AudioStream
from src.audio.buffer import AudioBuffer
from src.features.extract import compute_spectrogram

# Labels
LABELS = ["SPEECH", "CLAP", "NOISE"]
frame_count = 0

last_pred = None
last_time = 0
COOLDOWN = 0.3  # seconds

SAMPLE_RATE = 16000
BUFFER_SIZE = int(SAMPLE_RATE * 0.5)

buffer = AudioBuffer(BUFFER_SIZE)

# Model (same as training)
class AudioCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(1, 8, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(8, 16, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4, 4))  
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 64),    
            nn.ReLU(),
            nn.Linear(64, 3)
        )

    def forward(self, x):
        x = self.conv(x)
        return self.fc(x)

# Load model
model = AudioCNN()
model.load_state_dict(torch.load("models/audio_model.pth"))
model.eval()

def callback(indata, frames, time_info, status):
    global frame_count
    frame_count += 1

    # Skip most frames (run model less frequently)
    if frame_count % 2 != 0:
         return
    if status:
        print(status)

    audio = indata[:, 0]

    buffer.update(audio)
    full_audio = buffer.get()[-8000:]

    spec = compute_spectrogram(full_audio)
    spec = spec[np.newaxis, np.newaxis, :, :]

    spec_tensor = torch.tensor(spec, dtype=torch.float32)

    global last_pred, last_time

    with torch.no_grad():
        output = model(spec_tensor)
        probs = torch.softmax(output, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred].item()

    current_time = time.time()

    if confidence > 0.5 and pred != last_pred and (current_time - last_time > COOLDOWN):
        print(f"🎙️ {LABELS[pred]} detected ({confidence:.2f})")
    last_pred = pred
    last_time = current_time


def main():
    stream = AudioStream(samplerate=16000)

    print("🎙️ Real-time prediction running... (Ctrl+C to stop)")

    stream.start(callback)

    import time
    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nStopping...")