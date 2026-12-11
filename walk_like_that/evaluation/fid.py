import numpy as np


def frechet_distance(real, generated):
    """FID on classifier features; PSD sandwich avoids complex matrix square roots."""
    real, generated = np.asarray(real, dtype=np.float64), np.asarray(generated, dtype=np.float64)
    if real.ndim != 2 or generated.ndim != 2 or real.shape[1] != generated.shape[1] or min(len(real), len(generated)) < 2:
        raise ValueError('FID needs >=2 feature samples from each distribution with matching dimension')
    first, second = np.cov(real, rowvar=False), np.cov(generated, rowvar=False)
    first, second = np.atleast_2d(first), np.atleast_2d(second)
    eigenvalues, vectors = np.linalg.eigh(first)
    root = (vectors * np.sqrt(eigenvalues.clip(0))) @ vectors.T
    sandwich = root @ second @ root
    trace = np.sqrt(np.linalg.eigvalsh((sandwich+sandwich.T)/2).clip(0)).sum()
    value = np.square(real.mean(0)-generated.mean(0)).sum()+np.trace(first)+np.trace(second)-2*trace
    return float(max(value, 0.))
