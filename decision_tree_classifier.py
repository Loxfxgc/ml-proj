"""
Music Genre Classification — Decision Tree Classifier
Includes:
  - Decision Tree training with GridSearch over max_depth & criterion
  - Feature importance ranking
  - Tree structure visualisation (export_graphviz style via sklearn plot)
  - Confusion matrix + per-genre accuracy chart
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
import joblib, os


PALETTE = ['#3266ad','#D85A30','#639922','#BA7517','#534AB7',
           '#185FA5','#993C1D','#3B6D11','#854F0B','#3C3489']


def tune_decision_tree(X_train, y_train, cv=5):
    """GridSearchCV over depth and criterion."""
    param_grid = {
        'max_depth': [4, 6, 8, 10, 12, None],
        'criterion': ['gini', 'entropy'],
        'min_samples_split': [2, 5, 10],
    }
    base = DecisionTreeClassifier(random_state=42)
    grid = GridSearchCV(base, param_grid, cv=cv, scoring='accuracy', n_jobs=-1, verbose=0)
    grid.fit(X_train, y_train)
    print(f"\n[DT] Best params  : {grid.best_params_}")
    print(f"[DT] CV accuracy  : {grid.best_score_:.4f}")
    return grid.best_estimator_, grid.best_params_


def train_decision_tree(X_train, y_train, max_depth=8, criterion='gini'):
    """Fit a Decision Tree with fixed hyperparameters."""
    model = DecisionTreeClassifier(
        max_depth=max_depth, criterion=criterion,
        min_samples_split=5, random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate_dt(model, X_test, y_test, label_names, out_dir='outputs'):
    """Evaluate and save confusion matrix."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n[DT] Test Accuracy : {acc:.4f}  ({acc*100:.1f}%)")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=label_names))

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)
    disp.plot(ax=ax, cmap='Purples', colorbar=True, xticks_rotation=45)
    ax.set_title('Decision Tree Confusion Matrix', fontsize=14, fontweight='bold', pad=12)
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'dt_confusion_matrix.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {path}")
    return acc, y_pred, cm


def plot_feature_importance(model, feature_names, out_dir='outputs', top_n=12):
    """Horizontal bar chart of feature importances."""
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1][:top_n]
    names = [feature_names[i] for i in idx]
    vals  = importances[idx]

    colors = ['#534AB7' if v > vals.mean() else '#AFA9EC' for v in vals]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(names[::-1], vals[::-1] * 100, color=colors[::-1],
            edgecolor='white', height=0.6)
    for i, (n, v) in enumerate(zip(names[::-1], vals[::-1])):
        ax.text(v * 100 + 0.3, i, f'{v*100:.1f}%', va='center', fontsize=9)
    ax.set_xlabel('Feature Importance (%)', fontsize=12)
    ax.set_title('Decision Tree: Feature Importances', fontsize=14, fontweight='bold')
    ax.set_xlim(0, vals.max() * 100 + 8)
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(out_dir, 'dt_feature_importance.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {path}")


def plot_tree_structure(model, feature_names, label_names,
                        out_dir='outputs', max_depth=3):
    """Visualise top levels of the decision tree."""
    fig, ax = plt.subplots(figsize=(20, 8))
    plot_tree(model, max_depth=max_depth,
              feature_names=feature_names,
              class_names=label_names,
              filled=True, rounded=True,
              impurity=True, proportion=False,
              ax=ax, fontsize=8)
    ax.set_title(f'Decision Tree Structure (top {max_depth} levels)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(out_dir, 'dt_tree_structure.png')
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {path}")


def plot_per_genre_accuracy(y_test, y_pred, label_names, out_dir='outputs'):
    """Bar chart: per-genre accuracy for Decision Tree."""
    cm = confusion_matrix(y_test, y_pred)
    per_genre = cm.diagonal() / cm.sum(axis=1)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(label_names, per_genre * 100,
                   color=PALETTE, edgecolor='white', height=0.6)
    for bar, val in zip(bars, per_genre):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f'{val*100:.1f}%', va='center', fontsize=10)
    ax.set_xlabel('Accuracy (%)', fontsize=12)
    ax.set_title('Decision Tree: Per-Genre Accuracy', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 110)
    ax.axvline(per_genre.mean() * 100, color='gray', linestyle='--',
               linewidth=1.2, label=f'Mean {per_genre.mean()*100:.1f}%')
    ax.legend(fontsize=10)
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(out_dir, 'dt_per_genre_accuracy.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {path}")


if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from src.preprocessing import load_data, preprocess

    df = load_data()
    X_train, X_test, y_train, y_test, scaler, le, feature_names = preprocess(df)
    label_names = list(le.classes_)

    model, best_params = tune_decision_tree(X_train, y_train)
    acc, y_pred, cm = evaluate_dt(model, X_test, y_test, label_names, out_dir='../outputs')
    plot_feature_importance(model, feature_names, out_dir='../outputs')
    plot_tree_structure(model, feature_names, label_names, out_dir='../outputs')
    plot_per_genre_accuracy(y_test, y_pred, label_names, out_dir='../outputs')

    joblib.dump(model, '../models/dt_model.pkl')
    print("\nModel saved → models/dt_model.pkl")
