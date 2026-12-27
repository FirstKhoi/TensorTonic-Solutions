import numpy as np

def scaled_dot_product_attention(Q: list, K: list, V: list) -> np.ndarray:
    """
    Returns the scaled-attention output as a float64 array.
    """
    q = np.array(Q, dtype=float)
    k = np.array(K, dtype=float)
    v = np.array(V, dtype=float)

    d_k = q.shape[1]
    S = (q @ k.T) / np.sqrt(d_k)

    S = S - np.max(S, axis=1, keepdims=True)
    expS = np.exp(S)
    P = expS / np.sum(expS, axis=1, keepdims=True)
    return P @ V