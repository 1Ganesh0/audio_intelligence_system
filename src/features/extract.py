import librosa
import numpy as np

def compute_spectrogram(audio, sr=16000):
    spectrogram = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=64
    )

    log_spec = librosa.power_to_db(spectrogram, ref=np.max)

    return log_spec