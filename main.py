"""
Music Genre Classification
==========================
Main pipeline — run this script to execute the full project:

    python main.py

Steps:
  1. Generate / load audio features dataset
  2. Preprocess (scale, encode, split)
  3. Train & evaluate KNN  (find best K via CV)
  4. Train & evaluate Decision Tree  (GridSearch tuning)
  5. Compare models & generate all plots
  6. Save trained models to models/
"""

import os, sys, time
import numpy as np
import joblib

# ── Path setup ───────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from data.generate_dataset     import generate
from src.preprocessing          import load_data, preprocess
from src.knn_classifier         import (find_best_k, train_knn,
                                        evaluate_knn, plot_k_curve,
                                        plot_per_genre_accuracy as knn_genre_plot)
from src.decision_tree_classifier import (tune_decision_tree, evaluate_dt,
                                          plot_feature_importance,
                                          plot_tree_structure,
                                          plot_per_genre_accuracy as dt_genre_plot)
from src.evaluation             import (plot_model_comparison,
                                        plot_feature_distributions,
                                        print_summary)
from sklearn.metrics import confusion_matrix, f1_score


OUT_DIR    = os.path.join(ROOT, 'outputs')
MODEL_DIR  = os.path.join(ROOT, 'models')
DATA_CSV   = os.path.join(ROOT, 'data', 'features.csv')

os.makedirs(OUT_DIR,   exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def banner(msg):
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


def genre_acc_list(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    return list(cm.diagonal() / cm.sum(axis=1))


def main():
    t0 = time.time()
    banner("MUSIC GENRE CLASSIFICATION — FULL PIPELINE")

    # ── 1. Dataset ──────────────────────────────────────────────────────────
    banner("Step 1 / 5 — Dataset")
    df = load_data(DATA_CSV)
    if not os.path.exists(DATA_CSV):
        df.to_csv(DATA_CSV, index=False)
        print(f"  Dataset saved → {DATA_CSV}")
    print(f"  Shape : {df.shape[0]} tracks × {df.shape[1]} columns")
    print(f"  Genres: {sorted(df['label'].unique())}")
    print(f"  Counts:\n{df['label'].value_counts().to_string()}")

    # Feature distribution plots (done before split)
    plot_feature_distributions(df, out_dir=OUT_DIR)

    # ── 2. Preprocessing ────────────────────────────────────────────────────
    banner("Step 2 / 5 — Preprocessing")
    X_train, X_test, y_train, y_test, scaler, le, feature_names = preprocess(df)
    label_names = list(le.classes_)
    print(f"  Train : {X_train.shape}  |  Test : {X_test.shape}")
    print(f"  Features used: {feature_names}")
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.pkl'))
    joblib.dump(le,     os.path.join(MODEL_DIR, 'label_encoder.pkl'))

    # ── 3. KNN ──────────────────────────────────────────────────────────────
    banner("Step 3 / 5 — K-Nearest Neighbors")
    best_k, k_results = find_best_k(X_train, y_train, k_range=range(1, 22, 2))
    plot_k_curve(k_results, best_k, out_dir=OUT_DIR)

    knn_model = train_knn(X_train, y_train, k=best_k)
    knn_acc, y_pred_knn, _ = evaluate_knn(
        knn_model, X_test, y_test, label_names, out_dir=OUT_DIR)
    knn_genre_plot(y_test, y_pred_knn, label_names, out_dir=OUT_DIR)

    joblib.dump(knn_model, os.path.join(MODEL_DIR, 'knn_model.pkl'))
    print(f"  Model saved → models/knn_model.pkl")

    # ── 4. Decision Tree ────────────────────────────────────────────────────
    banner("Step 4 / 5 — Decision Tree")
    dt_model, best_params = tune_decision_tree(X_train, y_train)
    dt_acc, y_pred_dt, _ = evaluate_dt(
        dt_model, X_test, y_test, label_names, out_dir=OUT_DIR)
    plot_feature_importance(dt_model, feature_names, out_dir=OUT_DIR)
    plot_tree_structure(dt_model, feature_names, label_names, out_dir=OUT_DIR)
    dt_genre_plot(y_test, y_pred_dt, label_names, out_dir=OUT_DIR)

    joblib.dump(dt_model, os.path.join(MODEL_DIR, 'dt_model.pkl'))
    print(f"  Model saved → models/dt_model.pkl")

    # ── 5. Comparison ───────────────────────────────────────────────────────
    banner("Step 5 / 5 — Model Comparison")
    results = {
        'KNN': {
            'acc': knn_acc,
            'f1':  f1_score(y_test, y_pred_knn, average='macro'),
            'per_genre_acc': genre_acc_list(y_test, y_pred_knn),
            'y_test': y_test, 'y_pred': y_pred_knn,
        },
        'Decision Tree': {
            'acc': dt_acc,
            'f1':  f1_score(y_test, y_pred_dt, average='macro'),
            'per_genre_acc': genre_acc_list(y_test, y_pred_dt),
            'y_test': y_test, 'y_pred': y_pred_dt,
        },
    }
    plot_model_comparison(results, out_dir=OUT_DIR)
    print_summary(results)

    elapsed = time.time() - t0
    banner(f"DONE  —  {elapsed:.1f} seconds")
    print(f"\n  All outputs saved to: {OUT_DIR}/")
    print(f"  Trained models in  : {MODEL_DIR}/\n")


if __name__ == '__main__':
    main()
