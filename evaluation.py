"""
Music Genre Classification — Model Comparison & Evaluation
Generates:
  - Side-by-side accuracy comparison (KNN vs Decision Tree)
  - Per-genre F1 heatmap
  - Feature distribution plots by genre
  - Overall summary report
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
import os

PALETTE = ['#3266ad','#D85A30','#639922','#BA7517','#534AB7',
           '#185FA5','#993C1D','#3B6D11','#854F0B','#3C3489']

GENRES = ['blues','classical','country','disco','hiphop',
          'jazz','metal','pop','reggae','rock']


def plot_model_comparison(results: dict, out_dir='outputs'):
    """
    results = {
        'KNN':           {'acc': 0.82, 'f1': 0.81, 'per_genre_acc': [...], 'y_test': [...], 'y_pred': [...]},
        'Decision Tree': {'acc': 0.76, 'f1': 0.75, 'per_genre_acc': [...], ...},
    }
    """
    os.makedirs(out_dir, exist_ok=True)
    models = list(results.keys())
    colors = ['#3266ad', '#534AB7']

    # ── 1. Overall accuracy & F1 bar chart ────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric in zip(axes, ['acc', 'f1']):
        vals = [results[m][metric] * 100 for m in models]
        bars = ax.bar(models, vals, color=colors, width=0.4, edgecolor='white')
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{v:.1f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
        ax.set_ylim(0, 100)
        ax.set_ylabel('Score (%)', fontsize=12)
        title = 'Test Accuracy' if metric == 'acc' else 'Macro F1 Score'
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.suptitle('KNN vs Decision Tree — Overall Performance',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'comparison_overall.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved → comparison_overall.png")

    # ── 2. Per-genre accuracy grouped bar chart ───────────────────────────────
    genre_accs = {m: results[m]['per_genre_acc'] for m in models}
    x = np.arange(len(GENRES))
    width = 0.35
    fig, ax = plt.subplots(figsize=(13, 6))
    for i, (m, col) in enumerate(zip(models, colors)):
        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, [v*100 for v in genre_accs[m]],
                      width, label=m, color=col, alpha=0.85, edgecolor='white')
    ax.set_xticks(x)
    ax.set_xticklabels([g.capitalize() for g in GENRES], fontsize=10)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('Per-Genre Accuracy: KNN vs Decision Tree',
                 fontsize=14, fontweight='bold')
    ax.set_ylim(0, 110)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'comparison_per_genre.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved → comparison_per_genre.png")

    # ── 3. Precision / Recall / F1 heatmap ───────────────────────────────────
    metrics_data = {}
    for m in models:
        p = precision_score(results[m]['y_test'], results[m]['y_pred'], average=None, zero_division=0)
        r = recall_score   (results[m]['y_test'], results[m]['y_pred'], average=None, zero_division=0)
        f = f1_score       (results[m]['y_test'], results[m]['y_pred'], average=None, zero_division=0)
        metrics_data[m] = np.stack([p, r, f], axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    metric_labels = ['Precision', 'Recall', 'F1']
    genre_labels  = [g.capitalize() for g in GENRES]
    cmaps = ['Blues', 'Purples']
    for ax, m, cmap in zip(axes, models, cmaps):
        df_heat = pd.DataFrame(metrics_data[m], index=metric_labels, columns=genre_labels)
        sns.heatmap(df_heat, ax=ax, cmap=cmap, annot=True, fmt='.2f',
                    vmin=0.4, vmax=1.0, linewidths=0.5, cbar_kws={'shrink': 0.8})
        ax.set_title(f'{m} — Precision / Recall / F1', fontsize=12, fontweight='bold')
        ax.tick_params(axis='x', rotation=40)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'comparison_heatmap.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved → comparison_heatmap.png")


def plot_feature_distributions(df, features=None, out_dir='outputs'):
    """Violin plots of top features split by genre."""
    if features is None:
        features = ['spectral_centroid', 'tempo', 'zero_crossing_rate', 'mfcc1']
    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    palette = {g: c for g, c in zip(GENRES, PALETTE)}

    for ax, feat in zip(axes, features):
        data = df[['label', feat]].copy()
        order = sorted(GENRES)
        sns.violinplot(data=data, x='label', y=feat, ax=ax,
                       palette=palette, order=order, inner='box', linewidth=1)
        ax.set_title(feat.replace('_', ' ').title(), fontsize=12, fontweight='bold')
        ax.set_xlabel('Genre', fontsize=10)
        ax.set_ylabel(feat, fontsize=10)
        ax.tick_params(axis='x', rotation=35, labelsize=9)
        ax.grid(axis='y', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.suptitle('Audio Feature Distributions by Genre',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'feature_distributions.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved → feature_distributions.png")


def print_summary(results):
    """Print a formatted performance summary table."""
    print("\n" + "="*60)
    print("  MUSIC GENRE CLASSIFICATION — SUMMARY REPORT")
    print("="*60)
    header = f"{'Model':<20} {'Accuracy':>10} {'Macro F1':>10}"
    print(header)
    print("-"*60)
    for m, r in results.items():
        print(f"{m:<20} {r['acc']*100:>9.1f}% {r['f1']:>10.4f}")
    print("="*60)
    print("\nPer-genre accuracy breakdown:")
    header2 = f"{'Genre':<14}" + "".join(f"{m[:8]:>10}" for m in results)
    print(header2)
    print("-"*60)
    for i, g in enumerate(GENRES):
        row = f"{g.capitalize():<14}"
        for r in results.values():
            row += f"{r['per_genre_acc'][i]*100:>9.1f}%"
        print(row)
    print("="*60)


if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from src.preprocessing import load_data, preprocess
    from src.knn_classifier import find_best_k, train_knn
    from src.decision_tree_classifier import tune_decision_tree
    from sklearn.metrics import confusion_matrix, f1_score

    df = load_data()
    X_train, X_test, y_train, y_test, scaler, le, feature_names = preprocess(df)
    label_names = list(le.classes_)

    best_k, _ = find_best_k(X_train, y_train)
    knn = train_knn(X_train, y_train, k=best_k)
    y_pred_knn = knn.predict(X_test)

    dt, _ = tune_decision_tree(X_train, y_train)
    y_pred_dt = dt.predict(X_test)

    def genre_acc(y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred)
        return list(cm.diagonal() / cm.sum(axis=1))

    results = {
        'KNN': {
            'acc': (y_pred_knn == y_test).mean(),
            'f1': f1_score(y_test, y_pred_knn, average='macro'),
            'per_genre_acc': genre_acc(y_test, y_pred_knn),
            'y_test': y_test, 'y_pred': y_pred_knn,
        },
        'Decision Tree': {
            'acc': (y_pred_dt == y_test).mean(),
            'f1': f1_score(y_test, y_pred_dt, average='macro'),
            'per_genre_acc': genre_acc(y_test, y_pred_dt),
            'y_test': y_test, 'y_pred': y_pred_dt,
        },
    }

    plot_model_comparison(results, out_dir='../outputs')
    plot_feature_distributions(df, out_dir='../outputs')
    print_summary(results)
