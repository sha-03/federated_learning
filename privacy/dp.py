import numpy as np

def apply_differential_privacy(weights, sigma=0.01):
    """
    Applies Gaussian noise to the local model weights before sending to the server.
    Ensures that exact weights are obscured, protecting raw data privacy.
    
    Args:
        weights: List of numpy arrays containing the model parameters.
        sigma: Standard deviation of the Gaussian noise.
    """
    noisy_weights = []
    for w in weights:
        noise = np.random.normal(0, sigma, w.shape)
        noisy_weights.append(w + noise)
    return noisy_weights
