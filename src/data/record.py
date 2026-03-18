import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import os
import shutil

SAMPLE_RATE = 16000
DURATION = 2  # seconds

DATA_PATH = "data"
LABELS = ["speech", "clap", "noise"]
SAMPLES_PER_CLASS = 15  # change if needed


# 🔥 Delete old dataset
def reset_data_folder():
    if os.path.exists(DATA_PATH):
        shutil.rmtree(DATA_PATH)
    os.makedirs(DATA_PATH)
    print("✅ Old dataset deleted and reset.\n")


# 🎙️ Record audio
def record_audio(label, index):
    print(f"\n🎙️ Recording {label.upper()} #{index+1}...")

    audio = sd.rec(int(DURATION * SAMPLE_RATE),
                   samplerate=SAMPLE_RATE,
                   channels=1)
    sd.wait()

    audio = audio.flatten()

    folder = os.path.join(DATA_PATH, label)
    os.makedirs(folder, exist_ok=True)

    filename = os.path.join(folder, f"{label}_{index}.wav")
    wav.write(filename, SAMPLE_RATE, audio)

    print(f"✅ Saved: {filename}")


# 🚀 Main recording loop
def main():
    reset_data_folder()

    for label in LABELS:
        print(f"\n===== Recording {label.upper()} samples =====")

        for i in range(SAMPLES_PER_CLASS):
            input(f"\nPress ENTER to record {label} sample {i+1}...")
            record_audio(label, i)

    print("\n🎉 Dataset recording complete!")


if __name__ == "__main__":
    main()