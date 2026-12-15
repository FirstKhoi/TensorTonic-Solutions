import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transpose as a float64 array.
    """
    A = np.array(A, dtype=np.float64)
    rows, cols = A.shape
    origin = np.empty((cols, rows))
    for i in range(rows):
        for j in range(cols):
            origin[j, i] = A[i, j]

    return origin
    