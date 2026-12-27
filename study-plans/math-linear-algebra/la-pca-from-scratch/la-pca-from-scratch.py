import numpy as np

def pca_project(X: list, n_components: int) -> np.ndarray:
    """
    Returns the projected samples as a float64 array.
    """
    X = np.array(X, dtype=float)

    X_c = X - np.mean(X, axis=0, keepdims=True)

    C = X_c.T @ X_c / (X.shape[0] - 1)

    eigenvalues, eigenvectors = np.linalg.eig(C)
    idx = np.argsort(eigenvalues)[::-1]
    V = eigenvectors[:, idx[:n_components]]
    return X_c @ V
    