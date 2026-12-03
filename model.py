from sklearn.linear_model import LogisticRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline


def get_model(name, k=5, C=1.0, degree=2, alpha=1.0):
    """
    Returns a scikit-learn model based on name and hyperparameters.
    All regularisation parameters are properly wired through.
    """
    if name == "Logistic Regression":
        return LogisticRegression(C=C, max_iter=1000)

    elif name == "KNN":
        return KNeighborsClassifier(n_neighbors=k)

    elif name == "SVM":
        return SVC(C=C, kernel='rbf', probability=True)

    elif name == "Polynomial Regression":
        return make_pipeline(PolynomialFeatures(degree), Ridge(alpha=alpha))

    elif name == "Ridge Regression":
        return Ridge(alpha=alpha)

    elif name == "Lasso Regression":
        return Lasso(alpha=alpha, max_iter=5000)

    elif name == "Decision Tree":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(max_depth=degree)

    return None


def get_all_classifiers(k=5, C=1.0):
    """Returns all classifiers for model comparison panel."""
    return {
        "Logistic Regression": LogisticRegression(C=C, max_iter=1000),
        "KNN": KNeighborsClassifier(n_neighbors=k),
        "SVM": SVC(C=C, kernel='rbf'),
        "Decision Tree": __import__('sklearn.tree', fromlist=['DecisionTreeClassifier']).DecisionTreeClassifier(max_depth=5),
    }
