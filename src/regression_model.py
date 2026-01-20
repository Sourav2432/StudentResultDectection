import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


def train_regression(X_train, y_train):
    """Train a Linear Regression model to predict final marks."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def evaluate_regression(model, X_test, y_test):
    """Evaluate regression model and print MSE and R^2. Also print sample actual vs predicted."""
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print('\nRegression evaluation:')
    print(f'Mean Squared Error (MSE): {mse:.3f}')
    print(f'R^2 score: {r2:.3f}\n')

    # Show a small table of actual vs predicted for quick inspection
    try:
        df = pd.DataFrame({'actual': y_test.reset_index(drop=True), 'predicted': preds})
        print('Sample Actual vs Predicted marks:')
        print(df.head(10).to_string(index=False))
    except Exception:
        pass

    return preds, mse, r2
