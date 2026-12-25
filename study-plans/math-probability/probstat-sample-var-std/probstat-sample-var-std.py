import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns sample variance and standard deviation as Python floats.
    """
    x = np.array(x, dtype=float)
    n = len(x)
    x_mean = np.mean(x)
    center = x - x_mean
    
    sample_var = (1 / (n - 1)) * (np.sum(center ** 2))
    std = np.sqrt(sample_var)
    
    return {
        "variance": sample_var,
        "std_dev": std
    }