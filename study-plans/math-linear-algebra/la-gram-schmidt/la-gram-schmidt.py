import numpy as np

def gram_schmidt(vectors: list) -> np.ndarray:
    """
    Returns a float64 array whose rows form the ordered orthonormal basis.
    """
    v = np.array(vectors, dtype=np.float64)
    for i in range(v.shape[0]):
        v[i] /= np.linalg.norm(v[i])
        coef = v[i + 1:] @ v[i]
        v[i + 1:] -= np.outer(coef, v[i])
    return v