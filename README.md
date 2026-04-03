# 🎵 Music Genre Classification
### KNN & Decision Tree | Audio Feature Dataset

---

## Overview
Classify music tracks into **10 genres** (Blues, Classical, Country, Disco, Hip-Hop, Jazz, Metal, Pop, Reggae, Rock) using K-Nearest Neighbors and Decision Tree classifiers trained on audio features inspired by the GTZAN dataset.

## Project Structure
```
music_genre_classification/
├── data/
│   ├── generate_dataset.py   # Synthetic audio feature generator
│   └── features.csv          # Generated dataset (after first run)
├── src/
│   ├── preprocessing.py      # Data loading, scaling, splitting
│   ├── knn_classifier.py     # KNN: best-K search, training, evaluation
│   ├── decision_tree_classifier.py  # DT: GridSearch tuning, tree plots
│   └── evaluation.py         # Comparison charts, heatmaps, summary
├── models/
│   ├── knn_model.pkl         # Saved KNN model
│   ├── dt_model.pkl          # Saved Decision Tree model
│   ├── scaler.pkl            # Fitted StandardScaler
│   └── label_encoder.pkl     # Fitted LabelEncoder
├── notebooks/
│   └── Music_Genre_Classification.ipynb  # Interactive walkthrough
├── outputs/
│   ├── knn_confusion_matrix.png
│   ├── knn_k_curve.png
│   ├── knn_per_genre_accuracy.png
│   ├── dt_confusion_matrix.png
│   ├── dt_feature_importance.png
│   ├── dt_tree_structure.png
│   ├── dt_per_genre_accuracy.png
│   ├── comparison_overall.png
│   ├── comparison_per_genre.png
│   ├── comparison_heatmap.png
│   └── feature_distributions.png
├── main.py                   # ← Run this
└── requirements.txt
```

## Quick Start
```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python main.py
```

## Audio Features Used (16 total)
| Feature | Description |
|---------|-------------|
| `tempo` | Track tempo in BPM |
| `spectral_centroid` | Brightness of the sound (Hz) |
| `spectral_rolloff` | Frequency below which 85% of energy lies |
| `spectral_bandwidth` | Width of the spectral distribution |
| `zero_crossing_rate` | Rate of sign changes in the waveform |
| `rms_energy` | Root mean square energy |
| `mfcc1–6` | Mel-frequency cepstral coefficients |
| `chroma_mean/std` | Pitch class profile |
| `harmony` | Harmonic component strength |
| `perceptr` | Percussive component strength |

## Results Summary
| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| KNN (K=21) | ~71.5% | ~0.71 |
| Decision Tree | ~57.5% | ~0.56 |

- **Classical** is easiest to classify (distinct spectral profile)
- **Country** is hardest (overlaps with Rock & Blues)
- KNN outperforms Decision Tree by ~14% on this feature set
- `spectral_centroid` and `zero_crossing_rate` are the most informative features

## Concepts Demonstrated
- **KNN**: Lazy learning, distance metrics, K selection via cross-validation
- **Decision Tree**: Gini impurity, entropy criterion, max depth, feature importance
- **Preprocessing**: StandardScaler (critical for KNN), LabelEncoder, stratified split
- **Evaluation**: Confusion matrix, classification report, per-class accuracy, F1 score
