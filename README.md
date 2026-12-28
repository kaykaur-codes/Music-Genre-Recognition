# Music Genre Recognition

A machine learning project that classifies 10 music genres from audio files using classical ML techniques. Achieves **85% accuracy** on the GTZAN dataset.

## Project Pipeline

```
Audio File → 3-second Segments → Audio Features → SVM Classifier → Genre
```

## Overview

This project implements two approaches:

**Approach 1:** Audio File → Audio Features → Classical ML
**Approach 2:** Audio File → 3-second Segments → Audio Features → Classical ML

| Approach | Features | Rows | Accuracy |
|----------|----------|------|----------|
| 1 (Song-level) | 75 | 1,000 | ~71% |
| 2 (Segment-level) | 88 | 10,000 | **~85%** |

**Approach 2 is superior** because:
- More training examples (10 segments per song)
- Segment averaging reduces noise (weak segments outvoted)
- Added spectral contrast, dropped unreliable tempo

## Features Used

Per 3-second segment:
- **MFCC** (20) - timbre/texture
- **Chroma** (12) - pitch content
- **Spectral Contrast** (7) - peaks vs valleys
- **Spectral Centroid** (1) - brightness
- **Spectral Rolloff** (1) - frequency balance
- **Spectral Bandwidth** (1) - spread
- **Zero-Crossing Rate** (1) - noisiness
- **RMS** (1) - loudness

Total: 88 features per segment (mean + variance = 75)

## Genres

The model classifies 10 genres:
- blues, classical, country, disco, hiphop
- jazz, metal, pop, reggae, rock

## Model Visualization & Feature Analysis

Using **`genre_map_visualization.ipynb`**, the model's high-dimensional space (88 features) is explored through:
1. **t-SNE 2D Projections**: Visualizing how 3-second audio segments cluster by genre and mapping error locations.
2. **Genre Similarity Heatmaps**: Analyzing model confusion scores to see which genres sound alike to the SVM (e.g., rock vs pop overlapping).
3. **Decision Regions (PCA)**: Illustrating how an SVM carves out decision boundaries across principal components.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Feature Extraction (v2 - recommended)

```bash
jupyter segment_feature_extraction.ipynb
```

Creates `features_segments.csv` (10,000 rows).

### Model Training & Evaluation

```bash
jupyter segment_modelling.ipynb
```

Trains and tunes models. Best model saved as `best_model_segments.joblib`.

### Genre Mapping & Visualization

```bash
jupyter genre_map_visualization.ipynb
```

Visualizes t-SNE clusters, similarity heatmaps, and decision boundaries.

### Prediction Demo

```bash
jupyter prediction_demo.ipynb
```

Demonstrates predictions on:
1. External songs (your own music)
2. Held-out test songs (never seen in training)

### Programmatic Prediction

```python
from predict_genre import load_model, predict_song

model = load_model('best_model_segments.joblib')
result = predict_song('path/to/song.mp3', model)
print(f"Predicted genre: {result['genre']}")
```

## Results

### Overall Performance

| Metric | Value |
|--------|-------|
| Test Accuracy | 85% |
| Cross-Validation | 82% |
| Best Model | Tuned SVM (RBF kernel) |

### Per-Genre Recall

| Genre | Recall |
|-------|--------|
| disco | 70% (**improved most**) |
| reggae | 85% |
| rock | 70% |
| jazz | 95% |
| hiphop | 90% |
| pop | 85% |
| blues | 85% |
| metal | 85% |
| country | 90% |
| classical | 95% |

## Key Improvements from Approach 1 to 2

1. **Segment-level features**: 10 segments per song = more training data
2. **Feature engineering**: Added spectral contrast, removed tempo
3. **Song-level prediction**: Average segment scores to predict genre
4. **Proper evaluation**: Split by song, not by segment (no data leakage)

## File Structure

```
├── .gitignore
├── requirements.txt
├── README.md
├── predict_genre.py               # Prediction helper module
├── features_segments.csv          # Extracted features (10,000 rows)
├── best_model_segments.joblib     # Trained SVM model
├── genres/                        # GTZAN dataset (audio files)
├── music/                         # Your test songs (optional)
├── mgr.ipynb                      # Initial EDA and visualization
├── classical_ml.ipynb             # Approach 1 experiments
├── segment_feature_extraction.ipynb      # Feature extraction v2
├── segment_modelling.ipynb        # Model training and evaluation v2
├── genre_map_visualization.ipynb  # t-SNE maps, similarity & boundaries
└── prediction_demo.ipynb          # Live prediction demo
```

## References

- GTZAN Dataset (Official): [University of Victoria](http://opihi.cs.uvic.ca/sound/genres/) (Offline as of 2026-12-28)
- GTZAN Dataset (Mirror): [Kaggle - GTZAN Original](https://www.kaggle.com/datasets/kkomalpreetkaur022/gtzan-dataset-original/data)
- librosa: https://librosa.org/