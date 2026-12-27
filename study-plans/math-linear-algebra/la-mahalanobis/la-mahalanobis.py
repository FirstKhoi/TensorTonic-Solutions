import numpy as np

def mahalanobis_distance(x: list, mean: list, cov: list) -> float:
    """
    Returns the Mahalanobis distance as a Python float.
    """
    x = np.array(x, dtype=float)
    mean = np.array(mean, dtype=float)
    cov = np.array(cov, dtype=float)

    c = x - mean
    coeff = np.linalg.solve(cov, c)
    return float(np.sqrt(c.T @ coeff))