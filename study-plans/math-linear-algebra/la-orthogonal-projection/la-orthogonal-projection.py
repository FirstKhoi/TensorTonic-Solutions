import numpy as np

def projection_matrix(A: list) -> np.ndarray:
    """
    Returns the float64 projector onto the column space of A.
    """
    a = np.array(A, dtype=float)
    gram = a.T @ a
    x = np.linalg.solve(gram, a.T)
    return a @ x