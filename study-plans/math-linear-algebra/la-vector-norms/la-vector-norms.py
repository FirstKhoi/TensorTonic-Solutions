import numpy as np

def vector_norms(v: list) -> np.ndarray:
    """
    Returns a float64 array containing the L1, L2, and infinity norms.
    """
    v = np.array(v, dtype=np.float64)
    
    L1 = np.sum(np.abs(v))
    L2 = np.sqrt(np.sum(v ** 2))
    L_inf = np.max(np.abs(v))

    return np.array([L1, L2, L_inf], dtype=np.float64)