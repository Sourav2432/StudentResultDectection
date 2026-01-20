# Student Performance Prediction System

## Problem Statement

Predict students' final marks (regression) and whether a student will pass or fail (classification) using their attendance percentage, internal marks, and assignment score.

## Project Structure

- data/
  - student_data.csv (synthetic dataset — generated automatically if empty)
- src/
  - data_preprocessing.py
  - regression_model.py
  - classification_model.py
  - visualize.py
- main.py
- requirements.txt

## ML Concepts Used

- Data preprocessing: missing value imputation and feature scaling (StandardScaler).
- Regression: Linear Regression to predict continuous `final_marks`.
- Classification: Logistic Regression to predict binary `pass_fail` (pass if final_marks >= 40).
- Evaluation metrics: MSE, R² for regression; Accuracy, Confusion Matrix, Precision/Recall/F1 for classification.

## How to run

1. Create a virtual environment (recommended) and install requirements:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Run the pipeline:

```bash
python main.py
```

If `data/student_data.csv` is empty or missing, `main.py` will generate a synthetic dataset automatically.

## Evaluation

- Regression: Mean Squared Error (MSE) and R² measure how well predicted marks match actual marks.
- Classification: Accuracy shows overall correctness; Confusion Matrix and Classification Report give class-wise precision, recall, and F1-score.

## Notes for interview / internship

- Code is organized in modular functions and simple to extend (e.g., try different models or feature engineering).
- All scripts are beginner-friendly, well-commented, and suitable for demonstration in interviews.
