import numpy as np

def solve_linear_system(A: list, b: list) -> np.ndarray:
    """
    Returns the float64 solution vector.
    """
    a = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    return np.linalg.solve(a, b)
    