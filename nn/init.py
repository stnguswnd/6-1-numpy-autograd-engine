"""Reproducible normal initializers: returned arrays have (in, out) shape."""
import numpy as np


def initialize(in_features, out_features, method="he", rng=None):
    if in_features < 1 or out_features < 1:
        raise ValueError("layer widths must be positive")
    if method not in {"zero", "random", "he", "xavier"}:
        raise ValueError(f"unknown initialization: {method}")
    rng = np.random.default_rng() if rng is None else rng
    if method == "zero":
        return np.zeros((in_features, out_features), dtype=np.float64)
    scale = {"random": 1.0, "he": np.sqrt(2 / in_features),
             "xavier": np.sqrt(2 / (in_features + out_features))}[method]
    return rng.normal(0.0, scale, (in_features, out_features))


def zero(in_features, out_features, rng=None):
    return initialize(in_features, out_features, "zero", rng)


def random(in_features, out_features, rng=None):
    return initialize(in_features, out_features, "random", rng)


def he(in_features, out_features, rng=None):
    return initialize(in_features, out_features, "he", rng)


def xavier(in_features, out_features, rng=None):
    return initialize(in_features, out_features, "xavier", rng)
