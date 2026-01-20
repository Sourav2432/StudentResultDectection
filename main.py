"""Main pipeline for Student Performance Prediction System.

This script will generate a synthetic dataset if `data/student_data.csv` is empty,
then run preprocessing, train regression and classification models,
evaluate them, and save visualizations.
"""
import os
import numpy as np
import pandas as pd

from src.data_preprocessing import load_data, preprocess
from src.regression_model import train_regression, evaluate_regression
from src.classification_model import train_classification, evaluate_classification
from src.visualize import plot_actual_vs_predicted, plot_confusion_matrix


def generate_synthetic_dataset(path: str, n_samples: int = 500, random_state: int = 42):
    """Generate a synthetic dataset of student features and final marks.

    final_marks is generated as a weighted sum of features plus Gaussian noise,
    then clipped to the [0, 100] range.
    """
    rng = np.random.default_rng(random_state)
    attendance = rng.uniform(30, 100, size=n_samples).round(1)  # realistic range
    internal = rng.normal(loc=18, scale=6, size=n_samples).clip(0, 30).round(1)
    assignment = rng.normal(loc=13, scale=4, size=n_samples).clip(0, 20).round(1)

    # Weighted combination -> final marks
    final = (0.5 * attendance) + (1.6 * internal) + (1.0 * assignment) + rng.normal(0, 5, size=n_samples)
    final = np.clip(final, 0, 100).round(1)

    df = pd.DataFrame({
        'attendance_percentage': attendance,
        'internal_marks': internal,
        'assignment_score': assignment,
        'final_marks': final
    })

    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f'Generated synthetic dataset with {n_samples} samples at {path}')
    return df


def run_pipeline(data_path: str = os.path.join('data', 'student_data.csv')):
    # Create dataset if missing or empty
    if not os.path.exists(data_path) or os.path.getsize(data_path) <= 0:
        print('Dataset missing or empty — generating synthetic data...')
        generate_synthetic_dataset(data_path)

    # Load and preprocess
    df = load_data(data_path)
    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test, scaler = preprocess(df)

    # Regression: predict final_marks
    reg_model = train_regression(X_train, y_reg_train)
    preds_reg, mse, r2 = evaluate_regression(reg_model, X_test, y_reg_test)
    plot_actual_vs_predicted(y_reg_test.reset_index(drop=True), preds_reg)

    # Classification: predict pass/fail
    clf_model = train_classification(X_train, y_clf_train)
    preds_clf, acc, cm, report = evaluate_classification(clf_model, X_test, y_clf_test)
    plot_confusion_matrix(cm)


if __name__ == '__main__':
    run_pipeline()
