import numpy as np

def pseudoinverse(A: list) -> np.ndarray:
    """
    Returns the Moore-Penrose pseudoinverse as a float64 array.
    """
    a = np.array(A, dtype=float)
    U, S, Vt = np.linalg.svd(a, full_matrices=False)

    res = np.zeros((a.shape[1], a.shape[0]), dtype=float)
    for index in range(S.size):
        if S[index] > 1e-10:
            res += np.outer(Vt[index, :], U[:, index] / S[index])

    return res