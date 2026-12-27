import numpy as np

def whiten(X: list) -> np.ndarray:
    """
    Returns the whitened samples as a float64 array.
    """
    x = np.array(X, dtype=float)
    x_c = x - np.mean(x, axis=0, keepdims=True)
    C = x_c.T @ x_c / (x.shape[0] - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(C)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:,idx]
    m = eigenvectors.shape[1]

    for j in range(m):
        v = eigenvectors[:, j]
        idx = np.argmax(np.abs(v))
        if v[idx] < 0:
            eigenvectors[:, j] = (-1) * eigenvectors[:, j]


    mask = eigenvalues > 1e-10
    d = np.zeros_like(eigenvalues)
    d[mask] = np.sqrt(1 / eigenvalues[mask])
    return x_c @ eigenvectors @ np.diag(d)