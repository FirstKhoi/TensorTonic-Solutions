import numpy as np

def low_rank_approximation(A: list, r: int) -> np.ndarray:
    """
    Returns the best rank-r float64 approximation.
    """
    a = np.array(A, dtype=float)
    U, S, Vt = np.linalg.svd(a, full_matrices=False)

    U_r = U[:, :r]
    S_r = S[:r]
    Vt_r = Vt[:r, :]

    sigma_r = np.diag(S_r)

    a_approximation = U_r @ sigma_r @ Vt_r

    return a_approximation
