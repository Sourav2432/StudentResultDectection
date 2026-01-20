from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def train_classification(X_train, y_train):
    """Train a Logistic Regression classifier to predict pass/fail."""
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    return model


def evaluate_classification(model, X_test, y_test):
    """Evaluate classifier and print accuracy, confusion matrix, and classification report."""
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds)
    report = classification_report(y_test, preds)

    print('\nClassification evaluation:')
    print(f'Accuracy: {acc:.3f}\n')
    print('Confusion Matrix:')
    print(cm)
    print('\nClassification Report:')
    print(report)

    return preds, acc, cm, report
