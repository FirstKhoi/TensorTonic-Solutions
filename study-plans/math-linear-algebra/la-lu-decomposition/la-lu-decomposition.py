import numpy as np

def lu_decomposition(A: list) -> dict:
    """
    Returns a dictionary containing float64 arrays L and U.
    """
    a = np.array(A, dtype=float)
    n = a.shape[0]

    L = np.eye(n, dtype=np.float64)
    U = np.zeros((n, n), dtype=np.float64)

    for k in range(n):
        for j in range(k, n):
            U[k, j] = a[k, j] - np.dot(L[k, :k], U[:k, j])
        for i in range(k + 1, n):
            numerator = a[i, k] - np.dot(L[i, :k], U[:k, k])
            L[i, k] = numerator / U[k, k]

    return {"L": L, "U": U}