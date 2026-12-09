import numpy as np

def pca_project(X: list, n_components: int) -> np.ndarray:
    data = np.asarray(X, dtype=np.float64)
    centered = data - data.mean(axis=0)
    covariance = centered.T @ centered / (data.shape[0] - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, order]
    for index in range(eigenvectors.shape[1]):
        pivot = int(np.argmax(np.abs(eigenvectors[:, index])))
        if eigenvectors[pivot, index] < 0:
            eigenvectors[:, index] *= -1
    return np.asarray(centered @ eigenvectors[:, :n_components], dtype=np.float64)