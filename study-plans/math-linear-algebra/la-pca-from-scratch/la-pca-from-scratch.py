import numpy as np

def pca_project(X: list, n_components: int) -> np.ndarray:
    """
    Returns the projected samples as a float64 array.
    """
    X = np.array(X, dtype=float)

    X_center = X - np.mean(X, axis=0, keepdims=True)
    n = X.shape[0]
    corvariance = (X_center.T @ X_center) / (n - 1)
    eigenvalues, eigenvectors = np.linalg.eig(corvariance)
    idx = np.argsort(eigenvalues)[::-1]
    V = eigenvectors[:, idx[:n_components]]
    
    return X_center@V

    