"""
Music Genre Classification — K-Nearest Neighbors (KNN) Classifier
Includes:
  - KNN training with cross-validation to find best K
  - Evaluation: accuracy, classification report, confusion matrix
  - K vs accuracy curve
  - Distance-based neighbour inspection
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
import joblib, os


# ─── Colour palette (one per genre) ────────────────────────────────────────────
PALETTE = ['#3266ad','#D85A30','#639922','#BA7517','#534AB7',
           '#185FA5','#993C1D','#3B6D11','#854F0B','#3C3489']


def find_best_k(X_train, y_train, k_range=range(1, 22, 2), cv=5):
    """Grid-search over odd K values with cross-validation."""
    results = {}
    for k in k_range:
        scores = cross_val_score(
            KNeighborsClassifier(n_neighbors=k, metric='euclidean'),
            X_train, y_train, cv=cv, scoring='accuracy')
        results[k] = {'mean': scores.mean(), 'std': scores.std()}
    best_k = max(results, key=lambda k: results[k]['mean'])
    print(f"\n[KNN] Best K = {best_k}  "
          f"| CV accuracy = {results[best_k]['mean']:.4f} "
          f"± {results[best_k]['std']:.4f}")
    return best_k, results


def train_knn(X_train, y_train, k=5, metric='euclidean', weights='uniform'):
    """Fit a KNN model and return it."""
    model = KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights)
    model.fit(X_train, y_train)
    return model


def evaluate_knn(model, X_test, y_test, label_names, out_dir='outputs'):
    """Print metrics and save confusion-matrix plot."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n[KNN] Test Accuracy : {acc:.4f}  ({acc*100:.1f}%)")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=label_names))

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)
    disp.plot(ax=ax, cmap='Blues', colorbar=True, xticks_rotation=45)
    ax.set_title('KNN Confusion Matrix', fontsize=14, fontweight='bold', pad=12)
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'knn_confusion_matrix.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {path}")
    return acc, y_pred, cm


def plot_k_curve(k_results, best_k, out_dir='outputs'):
    """Plot cross-validated accuracy as a function of K."""
    ks   = sorted(k_results)
    means = [k_results[k]['mean'] for k in ks]
    stds  = [k_results[k]['std']  for k in ks]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.fill_between(ks,
                    [m - s for m, s in zip(means, stds)],
                    [m + s for m, s in zip(means, stds)],
                    alpha=0.15, color='#3266ad', label='±1 std')
    ax.plot(ks, means, 'o-', color='#3266ad', linewidth=2,
            markersize=6, label='CV accuracy')
    ax.axvline(best_k, color='#D85A30', linestyle='--', linewidth=1.5,
               label=f'Best K = {best_k}')
    ax.set_xlabel('Number of Neighbours (K)', fontsize=12)
    ax.set_ylabel('Cross-Validated Accuracy', fontsize=12)
    ax.set_title('KNN: Accuracy vs K', fontsize=14, fontweight='bold')
    ax.set_xticks(ks)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'knn_k_curve.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {path}")


def plot_per_genre_accuracy(y_test, y_pred, label_names, out_dir='outputs'):
    """Bar chart: per-genre accuracy for KNN."""
    cm = confusion_matrix(y_test, y_pred)
    per_genre = cm.diagonal() / cm.sum(axis=1)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(label_names, per_genre * 100,
                   color=PALETTE, edgecolor='white', height=0.6)
    for bar, val in zip(bars, per_genre):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f'{val*100:.1f}%', va='center', fontsize=10)
    ax.set_xlabel('Accuracy (%)', fontsize=12)
    ax.set_title('KNN: Per-Genre Accuracy', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 110)
    ax.axvline(per_genre.mean() * 100, color='gray', linestyle='--',
               linewidth=1.2, label=f'Mean {per_genre.mean()*100:.1f}%')
    ax.legend(fontsize=10)
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(out_dir, 'knn_per_genre_accuracy.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {path}")


if __name__ == '__main__':
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from src.preprocessing import load_data, preprocess

    df = load_data()
    X_train, X_test, y_train, y_test, scaler, le, _ = preprocess(df)
    label_names = list(le.classes_)

    best_k, k_results = find_best_k(X_train, y_train)
    plot_k_curve(k_results, best_k, out_dir='../outputs')

    model = train_knn(X_train, y_train, k=best_k)
    acc, y_pred, cm = evaluate_knn(model, X_test, y_test, label_names, out_dir='../outputs')
    plot_per_genre_accuracy(y_test, y_pred, label_names, out_dir='../outputs')

    joblib.dump(model, '../models/knn_model.pkl')
    print("\nModel saved → models/knn_model.pkl")
