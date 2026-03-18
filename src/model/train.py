import os
import numpy as np
import librosa
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

DATA_PATH = "data"
SAMPLE_RATE = 16000
LABELS = ["speech", "clap", "noise"]

X = []
y = []

# Load and process data
for label_idx, label in enumerate(LABELS):
    folder = os.path.join(DATA_PATH, label)

    for file in os.listdir(folder):
        file_path = os.path.join(folder, file)

        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)

        # Fix length to 2 sec
        if len(audio) < SAMPLE_RATE * 2:
            audio = np.pad(audio, (0, SAMPLE_RATE * 2 - len(audio)))
        else:
            audio = audio[:SAMPLE_RATE * 2]

        spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=64)
        spec = librosa.power_to_db(spec)

        X.append(spec)
        y.append(label_idx)

X = np.array(X)
y = np.array(y)

# Add channel dimension
X = X[:, np.newaxis, :, :]

# Train-test split
X_train, y_train = X, y
X_test, y_test = X, y

# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train)
y_test = torch.tensor(y_test)

# Model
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

            nn.AdaptiveAvgPool2d((4, 4))  # ✅ NEW LINE
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 64),    # ✅ UPDATED SIZE
            nn.ReLU(),
            nn.Linear(64, 3)
        )

    def forward(self, x):
        x = self.conv(x)
        return self.fc(x)

model = AudioCNN()

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training
for epoch in range(50):
    outputs = model(X_train)
    loss = criterion(outputs, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# Evaluation
with torch.no_grad():
    preds = model(X_test)
    predicted = torch.argmax(preds, dim=1)
    acc = (predicted == y_test).float().mean()

print(f"\nTest Accuracy: {acc:.2f}")
import os

os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/audio_model.pth")