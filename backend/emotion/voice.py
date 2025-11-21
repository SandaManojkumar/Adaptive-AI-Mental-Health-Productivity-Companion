import librosa
import numpy as np
from io import BytesIO
import soundfile as sf

def analyze_voice(audio_bytes):
    data, sr = sf.read(BytesIO(audio_bytes))

    features = {
        "pitch": float(np.mean(librosa.yin(data, fmin=50, fmax=300))),
        "energy": float(np.sum(data**2)),
        "tempo": librosa.beat.beat_track(y=data, sr=sr)[0]
    }

    emotion = {
        "stress": features["pitch"] / 300,
        "tired": 1 - min(features["energy"] / 50, 1),
        "happy": min(features["tempo"] / 200, 1)
    }
    return emotion
