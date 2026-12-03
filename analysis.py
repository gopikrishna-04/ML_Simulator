import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score


def analyze_data(X):
    """Returns correlation and statistical analysis of features."""
    df = pd.DataFrame(X)

    if df.shape[1] < 2:
        return df, pd.DataFrame()

    results = []
    cols = df.columns.tolist()
    for i in range(min(len(cols), 3)):
        for j in range(i + 1, min(len(cols), 4)):
            corr, p_value = pearsonr(df.iloc[:, i], df.iloc[:, j])
            results.append({
                "Feature Pair": f"F{i+1} vs F{j+1}",
                "Correlation": round(corr, 4),
                "Effect Size": "Strong" if abs(corr) > 0.5 else ("Moderate" if abs(corr) > 0.3 else "Weak"),
                "p-value": round(p_value, 6),
                "Significant": "✅ Yes" if p_value < 0.05 else "❌ No"
            })

    result = pd.DataFrame(results)
    return df, result


def get_regression_metrics(y_true, y_pred):
    """Returns a dict of regression evaluation metrics."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    mae = np.mean(np.abs(y_true - y_pred))
    return {"R² Score": round(r2, 4), "RMSE": round(rmse, 4), "MAE": round(mae, 4), "MSE": round(mse, 4)}


def plot_regression(df):
    """Scatter plot with regression line for first two features."""
    if df.shape[1] < 2:
        return None

    x = df.iloc[:, 0]
    y = df.iloc[:, 1]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(x, y, alpha=0.5, color='#2196F3', edgecolors='k', linewidths=0.4, s=30)

    m, b = np.polyfit(x, y, 1)
    x_line = np.linspace(x.min(), x.max(), 200)
    ax.plot(x_line, m * x_line + b, color='#F44336', linewidth=2, label=f'y = {m:.2f}x + {b:.2f}')

    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_title("Feature Regression Line", fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_regression_fit(X, y, y_pred, title="Regression Fit"):
    """Plots actual vs predicted for 1D regression."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Actual vs Predicted scatter
    ax = axes[0]
    ax.scatter(y, y_pred, alpha=0.5, color='#2196F3', edgecolors='k', linewidths=0.4, s=30)
    mn, mx = min(y.min(), y_pred.min()), max(y.max(), y_pred.max())
    ax.plot([mn, mx], [mn, mx], 'r--', linewidth=2, label='Perfect Fit')
    ax.set_xlabel("Actual Values")
    ax.set_ylabel("Predicted Values")
    ax.set_title("Actual vs Predicted", fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Residuals
    ax2 = axes[1]
    residuals = y - y_pred
    ax2.scatter(y_pred, residuals, alpha=0.5, color='#FF9800', edgecolors='k', linewidths=0.4, s=30)
    ax2.axhline(0, color='red', linestyle='--', linewidth=1.5)
    ax2.set_xlabel("Predicted Values")
    ax2.set_ylabel("Residuals")
    ax2.set_title("Residual Plot", fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13, fontweight='bold')
    fig.tight_layout()
    return fig


def plot_regularisation_comparison(X_train, y_train, alpha_range):
    """
    Compares L1 (Lasso) vs L2 (Ridge) regularisation.
    Shows how coefficients shrink with increasing alpha.
    """
    from sklearn.linear_model import Ridge, Lasso
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.pipeline import make_pipeline

    ridge_coefs, lasso_coefs = [], []

    for alpha in alpha_range:
        try:
            r = Ridge(alpha=alpha)
            r.fit(X_train, y_train)
            ridge_coefs.append(np.sum(np.abs(r.coef_)))
        except Exception:
            ridge_coefs.append(np.nan)
        try:
            l = Lasso(alpha=alpha, max_iter=5000)
            l.fit(X_train, y_train)
            lasso_coefs.append(np.sum(np.abs(l.coef_)))
        except Exception:
            lasso_coefs.append(np.nan)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(alpha_range, ridge_coefs, 'o-', color='#2196F3', label='Ridge (L2)', linewidth=2)
    ax.plot(alpha_range, lasso_coefs, 's-', color='#F44336', label='Lasso (L1)', linewidth=2)
    ax.set_xlabel("Regularisation Strength (α)", fontsize=11)
    ax.set_ylabel("Sum of |Coefficients|", fontsize=11)
    ax.set_title("L1 vs L2 Regularisation — Coefficient Shrinkage", fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_model_comparison(results_dict):
    """Bar chart comparing accuracy of multiple models."""
    models = list(results_dict.keys())
    scores = list(results_dict.values())

    colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0', '#F44336']
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(models, scores, color=colors[:len(models)], edgecolor='black', linewidth=0.7)

    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f'{score:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Model Comparison — Accuracy on Same Dataset", fontsize=12, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    return fig
