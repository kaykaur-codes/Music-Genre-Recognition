"""
Helper for predicting the genre of ONE song.

IMPORTANT: the feature settings in this file must stay identical to the ones in
segment_feature_extraction.ipynb. If they differ, the model receives numbers it
was never trained on and its predictions become meaningless.
"""
import numpy as np
import pandas as pd
import librosa
import joblib

# (feature name, number of rows it produces). Same list as the extraction notebook.
FEATURES = [('mfcc', 20), ('chroma', 12), ('contrast', 7), ('centroid', 1),
            ('rolloff', 1), ('bandwidth', 1), ('zcr', 1), ('rms', 1)]

# column names: for each feature, all the means first, then all the variances
names = []
for feat, n in FEATURES:
    names += [f'{feat}{i+1}_mean' for i in range(n)]
    names += [f'{feat}{i+1}_var' for i in range(n)]

SEGMENT_FRAMES = 129.3   # one training segment = about 129 frames (about 3 seconds)
MAX_SECONDS = 30         # training songs were 30 s clips, so longer songs are cut to 30 s


def load_model(path='best_model_segments.joblib'):
    return joblib.load(path)


def extract_segments(path):
    """Audio file -> table with one row of 88 features per ~3-second segment."""
    try:
        duration = librosa.get_duration(path=path)
        if duration > MAX_SECONDS + 1:
            # long song: take the middle 30 seconds, like the 30 s clips we trained on
            offset = (duration - MAX_SECONDS) / 2
            y, sr = librosa.load(path, offset=offset, duration=MAX_SECONDS)
        else:
            y, sr = librosa.load(path)
    except Exception as e:
        raise ValueError(f'could not read the audio file {path!r}: {e}')

    frames = {
        'mfcc':      librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20),
        'chroma':    librosa.feature.chroma_stft(y=y, sr=sr),
        'contrast':  librosa.feature.spectral_contrast(y=y, sr=sr),
        'centroid':  librosa.feature.spectral_centroid(y=y, sr=sr),
        'rolloff':   librosa.feature.spectral_rolloff(y=y, sr=sr),
        'bandwidth': librosa.feature.spectral_bandwidth(y=y, sr=sr),
        'zcr':       librosa.feature.zero_crossing_rate(y),
        'rms':       librosa.feature.rms(y=y),
    }

    n_frames = min(f.shape[1] for f in frames.values())
    n_segments = max(1, round(n_frames / SEGMENT_FRAMES))   # 10 for a 30 s clip
    groups = np.array_split(np.arange(n_frames), n_segments)

    rows = []
    for g in groups:
        row = []
        for feat, _ in FEATURES:
            part = frames[feat][:, g]
            row.append(part.mean(axis=1))
            row.append(part.var(axis=1))
        rows.append(np.concatenate(row))
    return pd.DataFrame(np.stack(rows), columns=names)


def predict_song(path, model):
    """Predict the genre of one song file.

    Same method that was evaluated: score every segment, average the scores over
    the song, and pick the genre with the highest average.
    """
    segments = extract_segments(path)

    if hasattr(model, 'predict_proba'):
        s = model.predict_proba(segments)
    else:
        s = model.decision_function(segments)      # SVM scores (not percentages!)

    scores = pd.Series(s.mean(axis=0), index=model.classes_).sort_values(ascending=False)
    return {
        'genre': scores.index[0],
        'scores': scores,                               # average score per genre
        'segment_votes': list(model.predict(segments)), # each segment's own guess
    }
