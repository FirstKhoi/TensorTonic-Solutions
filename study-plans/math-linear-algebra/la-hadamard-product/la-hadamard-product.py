import numpy as np

def hadamard_product(A: list, B: list) -> np.ndarray:
    """
    Returns the element-wise product as a float64 array.
    """
    a = np.array(A, dtype=np.float64)
    b = np.array(B, dtype=np.float64)

    return a * b