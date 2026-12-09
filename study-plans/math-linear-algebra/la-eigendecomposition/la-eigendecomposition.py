import numpy as np

def eigendecompose(A: list) -> dict:
    """
    Returns sorted float64 eigenvalues and eigenvectors in a dictionary.
    """
    A = np.array(A, dtype=float)
    eig_val, eig_vec = np.linalg.eig(A)
    order = np.argsort(-eig_val)

    return {
        "eigenvalues": eig_val[order],
        "eigenvectors": eig_vec[order]
    }