import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.datasets import make_moons, make_blobs, make_classification, make_regression

DATASET_DESCRIPTIONS = {
    "Moons": "Two interleaving half-circles. Tests non-linear classifiers. Noise increases overlap between classes.",
    "Blobs": "Gaussian clusters. Good for testing distance-based models like KNN. Higher noise spreads clusters.",
    "Classification": "Multi-feature linear classification dataset. Good baseline for Logistic Regression & SVM.",
    "Regression": "1D continuous output dataset. Use with Polynomial/Ridge/Lasso Regression models.",
}


def get_dataset(name, noise=0.2, n_samples=300):
    """Returns X, y for a named synthetic dataset."""
    n_samples = int(n_samples)
    if name == "Moons":
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=42)
    elif name == "Blobs":
        X, y = make_blobs(n_samples=n_samples, centers=2, cluster_std=noise * 3 + 0.5, random_state=42)
    elif name == "Regression":
        X, y = make_regression(n_samples=n_samples, n_features=1, noise=noise * 50 + 5, random_state=42)
    else:
        X, y = make_classification(
            n_samples=n_samples,
            n_features=2,
            n_classes=2,
            n_redundant=0,
            n_clusters_per_class=1,
            random_state=42
        )
    return X, y


def plot_decision_boundary(X, y, model, title="Decision Boundary"):
    """Plots decision boundary with data points."""
    if X.shape[1] != 2:
        return None

    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )

    try:
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
    except Exception:
        return None

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.contourf(xx, yy, Z, alpha=0.35, cmap="RdYlBu")
    ax.contour(xx, yy, Z, colors='k', linewidths=0.8, alpha=0.5)
    scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap="RdYlBu",
                         edgecolors="k", linewidths=0.6, s=40, zorder=3)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    return fig


def plot_bias_variance(X, y, model_fn, param_range, param_name="Complexity"):
    """
    Plots training error vs test error across a range of model complexities
    to illustrate bias-variance tradeoff.
    model_fn: callable that takes a param value and returns a fitted sklearn model
    """
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_squared_error

    train_errors, test_errors = [], []
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    for param in param_range:
        try:
            model = model_fn(param)
            model.fit(X_train, y_train)
            train_pred = model.predict(X_train)
            test_pred = model.predict(X_test)
            train_errors.append(1 - np.mean(train_pred == y_train) if y.dtype in [int, np.int64] else mean_squared_error(y_train, train_pred))
            test_errors.append(1 - np.mean(test_pred == y_test) if y.dtype in [int, np.int64] else mean_squared_error(y_test, test_pred))
        except Exception:
            train_errors.append(np.nan)
            test_errors.append(np.nan)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(param_range, train_errors, 'o-', color='#2196F3', label='Training Error', linewidth=2)
    ax.plot(param_range, test_errors, 's-', color='#F44336', label='Test Error', linewidth=2)

    # Find optimal region
    valid = [(i, te) for i, te in enumerate(test_errors) if not np.isnan(te)]
    if valid:
        best_i, best_val = min(valid, key=lambda x: x[1])
        ax.axvline(x=param_range[best_i], color='green', linestyle='--', alpha=0.6, label='Sweet Spot')

    # Shade regions
    mid = len(param_range) // 3
    ax.axvspan(param_range[0], param_range[mid], alpha=0.07, color='blue', label='Underfitting (High Bias)')
    ax.axvspan(param_range[-mid], param_range[-1], alpha=0.07, color='red', label='Overfitting (High Variance)')

    ax.set_xlabel(param_name, fontsize=12)
    ax.set_ylabel("Error", fontsize=12)
    ax.set_title("Bias-Variance Tradeoff", fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig
