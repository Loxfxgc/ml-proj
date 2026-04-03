"""
Music Genre Classification - Dataset Generator
Generates a realistic synthetic audio features dataset mimicking GTZAN.
Features: MFCCs, spectral centroid, spectral rolloff, spectral bandwidth,
          zero-crossing rate, tempo, chroma, RMS energy.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop',
          'jazz', 'metal', 'pop', 'reggae', 'rock']
TRACKS_PER_GENRE = 100

# Genre-specific audio feature profiles (mean, std)
PROFILES = {
    'blues': {
        'tempo': (120, 12), 'spectral_centroid': (1800, 300),
        'spectral_rolloff': (3500, 500), 'spectral_bandwidth': (1900, 250),
        'zero_crossing_rate': (0.072, 0.015), 'rms_energy': (0.12, 0.03),
        'mfcc1': (-155, 30), 'mfcc2': (120, 20), 'mfcc3': (-30, 15),
        'mfcc4': (20, 12), 'mfcc5': (-10, 10), 'mfcc6': (8, 8),
        'chroma_mean': (0.48, 0.06), 'chroma_std': (0.18, 0.04),
        'harmony': (0.55, 0.08), 'perceptr': (0.42, 0.07),
    },
    'classical': {
        'tempo': (88, 18), 'spectral_centroid': (1400, 400),
        'spectral_rolloff': (2800, 600), 'spectral_bandwidth': (2100, 350),
        'zero_crossing_rate': (0.045, 0.012), 'rms_energy': (0.09, 0.04),
        'mfcc1': (-120, 35), 'mfcc2': (105, 25), 'mfcc3': (-18, 12),
        'mfcc4': (14, 10), 'mfcc5': (-6, 8), 'mfcc6': (5, 6),
        'chroma_mean': (0.42, 0.07), 'chroma_std': (0.14, 0.03),
        'harmony': (0.72, 0.07), 'perceptr': (0.30, 0.06),
    },
    'country': {
        'tempo': (115, 14), 'spectral_centroid': (2200, 350),
        'spectral_rolloff': (4200, 550), 'spectral_bandwidth': (2000, 280),
        'zero_crossing_rate': (0.082, 0.016), 'rms_energy': (0.14, 0.03),
        'mfcc1': (-145, 28), 'mfcc2': (112, 18), 'mfcc3': (-22, 14),
        'mfcc4': (18, 11), 'mfcc5': (-8, 9), 'mfcc6': (6, 7),
        'chroma_mean': (0.51, 0.06), 'chroma_std': (0.19, 0.04),
        'harmony': (0.58, 0.07), 'perceptr': (0.46, 0.07),
    },
    'disco': {
        'tempo': (120, 8), 'spectral_centroid': (2600, 300),
        'spectral_rolloff': (5000, 500), 'spectral_bandwidth': (2300, 260),
        'zero_crossing_rate': (0.095, 0.014), 'rms_energy': (0.18, 0.03),
        'mfcc1': (-140, 25), 'mfcc2': (118, 17), 'mfcc3': (-25, 13),
        'mfcc4': (22, 11), 'mfcc5': (-12, 9), 'mfcc6': (9, 7),
        'chroma_mean': (0.55, 0.05), 'chroma_std': (0.17, 0.03),
        'harmony': (0.50, 0.07), 'perceptr': (0.60, 0.07),
    },
    'hiphop': {
        'tempo': (92, 10), 'spectral_centroid': (1950, 320),
        'spectral_rolloff': (3800, 520), 'spectral_bandwidth': (2050, 270),
        'zero_crossing_rate': (0.088, 0.017), 'rms_energy': (0.16, 0.035),
        'mfcc1': (-148, 28), 'mfcc2': (115, 19), 'mfcc3': (-28, 14),
        'mfcc4': (25, 12), 'mfcc5': (-15, 10), 'mfcc6': (11, 8),
        'chroma_mean': (0.49, 0.06), 'chroma_std': (0.21, 0.04),
        'harmony': (0.44, 0.07), 'perceptr': (0.55, 0.07),
    },
    'jazz': {
        'tempo': (108, 20), 'spectral_centroid': (1700, 350),
        'spectral_rolloff': (3200, 520), 'spectral_bandwidth': (1950, 260),
        'zero_crossing_rate': (0.065, 0.013), 'rms_energy': (0.11, 0.03),
        'mfcc1': (-138, 32), 'mfcc2': (108, 22), 'mfcc3': (-20, 13),
        'mfcc4': (16, 11), 'mfcc5': (-7, 9), 'mfcc6': (6, 7),
        'chroma_mean': (0.46, 0.07), 'chroma_std': (0.22, 0.05),
        'harmony': (0.68, 0.07), 'perceptr': (0.38, 0.06),
    },
    'metal': {
        'tempo': (140, 20), 'spectral_centroid': (3200, 400),
        'spectral_rolloff': (6200, 600), 'spectral_bandwidth': (2600, 300),
        'zero_crossing_rate': (0.130, 0.020), 'rms_energy': (0.22, 0.04),
        'mfcc1': (-160, 30), 'mfcc2': (125, 20), 'mfcc3': (-38, 16),
        'mfcc4': (28, 13), 'mfcc5': (-18, 11), 'mfcc6': (12, 8),
        'chroma_mean': (0.44, 0.06), 'chroma_std': (0.25, 0.05),
        'harmony': (0.38, 0.07), 'perceptr': (0.68, 0.07),
    },
    'pop': {
        'tempo': (118, 12), 'spectral_centroid': (2400, 320),
        'spectral_rolloff': (4800, 520), 'spectral_bandwidth': (2200, 260),
        'zero_crossing_rate': (0.090, 0.015), 'rms_energy': (0.17, 0.03),
        'mfcc1': (-142, 26), 'mfcc2': (116, 18), 'mfcc3': (-24, 13),
        'mfcc4': (21, 11), 'mfcc5': (-11, 9), 'mfcc6': (8, 7),
        'chroma_mean': (0.53, 0.05), 'chroma_std': (0.16, 0.03),
        'harmony': (0.52, 0.07), 'perceptr': (0.58, 0.07),
    },
    'reggae': {
        'tempo': (96, 10), 'spectral_centroid': (1900, 300),
        'spectral_rolloff': (3600, 490), 'spectral_bandwidth': (1900, 250),
        'zero_crossing_rate': (0.070, 0.013), 'rms_energy': (0.13, 0.03),
        'mfcc1': (-142, 27), 'mfcc2': (110, 18), 'mfcc3': (-22, 13),
        'mfcc4': (18, 11), 'mfcc5': (-9, 9), 'mfcc6': (7, 7),
        'chroma_mean': (0.50, 0.06), 'chroma_std': (0.20, 0.04),
        'harmony': (0.60, 0.07), 'perceptr': (0.50, 0.07),
    },
    'rock': {
        'tempo': (130, 16), 'spectral_centroid': (2800, 380),
        'spectral_rolloff': (5500, 580), 'spectral_bandwidth': (2450, 290),
        'zero_crossing_rate': (0.110, 0.018), 'rms_energy': (0.20, 0.04),
        'mfcc1': (-155, 28), 'mfcc2': (122, 19), 'mfcc3': (-35, 15),
        'mfcc4': (26, 12), 'mfcc5': (-16, 10), 'mfcc6': (11, 8),
        'chroma_mean': (0.47, 0.06), 'chroma_std': (0.23, 0.04),
        'harmony': (0.42, 0.07), 'perceptr': (0.65, 0.07),
    },
}

FEATURE_COLS = ['tempo', 'spectral_centroid', 'spectral_rolloff', 'spectral_bandwidth',
                'zero_crossing_rate', 'rms_energy', 'mfcc1', 'mfcc2', 'mfcc3',
                'mfcc4', 'mfcc5', 'mfcc6', 'chroma_mean', 'chroma_std',
                'harmony', 'perceptr']


def generate():
    rows = []
    for genre in GENRES:
        p = PROFILES[genre]
        for i in range(TRACKS_PER_GENRE):
            row = {'filename': f'{genre}.{i:05d}', 'label': genre}
            for feat, (mu, sigma) in p.items():
                row[feat] = np.random.normal(mu, sigma)
            rows.append(row)
    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


if __name__ == '__main__':
    df = generate()
    df.to_csv('features.csv', index=False)
    print(f"Dataset generated: {df.shape[0]} tracks × {df.shape[1]} columns")
    print(df['label'].value_counts())
