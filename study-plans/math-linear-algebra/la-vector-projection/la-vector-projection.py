import numpy as np

def vector_projection(u: list, v: list) -> np.ndarray:
    """
    Returns the float64 projection of u onto v.
    """
    u = np.array(u, dtype=float)
    v = np.array(v, dtype=float)
    p = ((u @ v) / (v @ v)) * v
    return p