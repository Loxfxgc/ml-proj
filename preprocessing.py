"""
Music Genre Classification - Preprocessing & Feature Engineering
Handles data loading, cleaning, scaling, and train/test splitting.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
import joblib, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from data.generate_dataset import generate, FEATURE_COLS, GENRES


def load_data(csv_path=None):
    """Load or generate the audio features dataset."""
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"Loaded dataset from {csv_path}: {df.shape}")
    else:
        print("Generating synthetic dataset...")
        df = generate()
    return df


def preprocess(df, test_size=0.2, random_state=42, apply_pca=False, n_components=10):
    """
    Full preprocessing pipeline:
    - Feature selection
    - Label encoding
    - Train/test split
    - Feature scaling (StandardScaler)
    - Optional PCA
    Returns: X_train, X_test, y_train, y_test, scaler, le, feature_names
    """
    X = df[FEATURE_COLS].values
    y = df['label'].values

    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=test_size, random_state=random_state, stratify=y_enc)

    # Scale
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    feature_names = FEATURE_COLS

    if apply_pca:
        pca = PCA(n_components=n_components, random_state=random_state)
        X_train_sc = pca.fit_transform(X_train_sc)
        X_test_sc  = pca.transform(X_test_sc)
        feature_names = [f'PC{i+1}' for i in range(n_components)]
        return X_train_sc, X_test_sc, y_train, y_test, scaler, le, feature_names, pca

    return X_train_sc, X_test_sc, y_train, y_test, scaler, le, feature_names


def get_feature_stats(df):
    """Return per-genre statistics for key features."""
    stats = {}
    for genre in GENRES:
        sub = df[df['label'] == genre][FEATURE_COLS]
        stats[genre] = {'mean': sub.mean().to_dict(), 'std': sub.std().to_dict()}
    return stats


if __name__ == '__main__':
    df = load_data()
    result = preprocess(df)
    X_train, X_test, y_train, y_test, scaler, le, feature_names = result
    print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")
    print(f"Classes: {list(le.classes_)}")
