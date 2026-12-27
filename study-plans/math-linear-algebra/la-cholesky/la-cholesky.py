import numpy as np

def cholesky_decompose(A: list):
    matrix = np.asarray(A, dtype=np.float64)
    n = matrix.shape[0]
    L = np.zeros((n, n), dtype=np.float64)
    for j in range(n):
        diagonal = matrix[j, j] - np.dot(L[j, :j], L[j, :j])
        if diagonal <= 0:
            return None
        L[j, j] = np.sqrt(diagonal)
        for i in range(j + 1, n):
            numerator = matrix[i, j] - np.dot(L[i, :j], L[j, :j])
            L[i, j] = numerator / L[j, j]
    return L
