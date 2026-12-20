import numpy as np

def pca_projection(X: list, k: int) -> list:
    """
    Returns the centered data projected onto the top components.
    """
    # Write code here
    
    X = np.array(X, dtype=float)
    n = X.shape[0]
    
    #1. Compute mean clustering
    X_new = np.mean(X, axis=0, keepdims=True)

    #2. Update new X
    X_c = X - X_new

    #3. Covariance
    C = (X_c.T @ X_c) / n

    vectors = np.linalg.eigh(C)[1]

    vectors = vectors[:, ::-1]

    w = vectors[:, :k]

    return X_c @ w

    
    