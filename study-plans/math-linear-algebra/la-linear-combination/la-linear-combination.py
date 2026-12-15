import numpy as np

def linear_combination(vectors: list, coefficients: list) -> np.ndarray:
    """
    Returns the weighted sum as a float64 vector.
    """
    vectors = np.array(vectors, dtype=np.float64) #(d x n)
    coefficients = np.array(coefficients, dtype=np.float64) # (n x m)

    return coefficients @ vectors