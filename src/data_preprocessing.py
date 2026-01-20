import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(path: str = os.path.join('data', 'student_data.csv')) -> pd.DataFrame:
    """Load dataset from CSV path."""
    df = pd.read_csv(path)
    return df


def preprocess(df: pd.DataFrame,
               feature_cols=None,
               test_size: float = 0.2,
               random_state: int = 42):
    """Preprocess the dataframe:
    - handle missing values (fill with mean)
    - derive pass/fail target
    - scale features with StandardScaler
    - train-test split

    Returns: X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test, scaler
    """
    if feature_cols is None:
        feature_cols = ['attendance_percentage', 'internal_marks', 'assignment_score']

    # Fill missing values with column mean -> simple and robust for synthetic data
    df[feature_cols] = df[feature_cols].fillna(df[feature_cols].mean())

    # Ensure final_marks column exists
    if 'final_marks' not in df.columns:
        raise ValueError('Dataset must contain `final_marks` column')

    # Create classification target: pass if final_marks >= 40
    df['pass_fail'] = (df['final_marks'] >= 40).astype(int)

    X = df[feature_cols].copy()
    y_reg = df['final_marks'].copy()
    y_clf = df['pass_fail'].copy()

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train-test split (same split for regression and classification)
    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X_scaled, y_reg, y_clf, test_size=test_size, random_state=random_state
    )

    return X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test, scaler
