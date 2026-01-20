import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def plot_actual_vs_predicted(y_true, y_pred, save_path=os.path.join('outputs', 'actual_vs_predicted.png')):
    """Scatter plot of actual vs predicted marks with a y=x reference line."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_true, y=y_pred, alpha=0.6)
    lims = [0, 100]
    plt.plot(lims, lims, '--', color='gray')
    plt.xlabel('Actual Final Marks')
    plt.ylabel('Predicted Final Marks')
    plt.title('Actual vs Predicted Final Marks')
    plt.xlim(0, 100)
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f'Saved Actual vs Predicted plot to {save_path}')


def plot_confusion_matrix(cm, save_path=os.path.join('outputs', 'confusion_matrix.png')):
    """Heatmap visualization for a confusion matrix."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f'Saved Confusion Matrix plot to {save_path}')
